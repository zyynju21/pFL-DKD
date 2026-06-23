from torch.utils.data import Dataset
import torch
import copy
from utils import Accuracy
from Server.ServerBase import Server
from Client.ClientPFL_DKD import ClientPFL_DKD
from tqdm import tqdm
import numpy as np
from utils import average_weights, average_weights_pks, full_trim, tr_mean
from mem_utils import MemReporter
import time
from sampling import LocalDataset, LocalDataloaders, partition_data
import gc
import torch.nn.functional as F
import math
from collections import defaultdict


class ServerPFL_DKD(Server):
    def __init__(
        self,
        args,
        global_model,
        Loader_train,
        Loaders_local_test,
        Loader_global_test,
        logger,
        device,
    ):
        super().__init__(
            args,
            global_model,
            Loader_train,
            Loaders_local_test,
            Loader_global_test,
            logger,
            device,
        )

    def Create_Clints(self):
        for idx in range(self.args.num_clients):
            self.LocalModels.append(
                ClientPFL_DKD(
                    self.args,
                    copy.deepcopy(self.global_model),
                    self.Loaders_train[idx],
                    self.Loaders_local_test[idx],
                    idx=idx,
                    logger=self.logger,
                    code_length=self.args.code_len,
                    num_classes=self.args.num_classes,
                    device=self.device,
                )
            )

    def global_knowledge_aggregation(self, features, soft_prediction):
        global_local_features = dict()
        global_local_soft_prediction = dict()
        for [label, features] in features.items():
            if len(features) > 1:
                feature = 0 * features[0].data
                for i in features:
                    feature += i.data
                global_local_features[label] = [feature / len(features)]
            else:
                global_local_features[label] = [features[0].data]

        for [label, soft_prediction] in soft_prediction.items():
            if len(soft_prediction) > 1:
                soft = 0 * soft_prediction[0].data
                for i in soft_prediction:
                    soft += i.data
                global_local_soft_prediction[label] = [soft / len(soft_prediction)]
            else:
                global_local_soft_prediction[label] = [soft_prediction[0].data]

        return global_local_features, global_local_soft_prediction

    def train(self):
        """
        每轮全局训练选择部分客户端，统计其数据分布。
        计算客户端的聚合权重pks ，动态调整其贡献度。
        客户端生成本地知识（特征原型和软预测），全局聚合时按类别加权平均。
        本地模型训练后，通过加权平均更新全局模型。
        """
        global_features = {}
        global_soft_prediction = {}
        reporter = MemReporter()
        start_time = time.time()
        train_loss = []
        old_nets_pool = []
        global_weights = self.global_model.state_dict()

        for epoch in tqdm(range(self.args.num_epochs)):
            Knowledges = []
            test_accuracy = 0
            local_weights, local_losses = [], []
            print(f"\n | Global Training Round : {epoch+1} |\n")
            # 随机选择m个客户端进行训练
            m = max(int(self.args.sampling_rate * self.args.num_clients), 1)
            idxs_users = np.random.choice(
                range(self.args.num_clients), m, replace=False
            )

            #####################################################################################
            ###

            T_c = []  # 样本类分布
            T_c_k = {}  # 收集每个客户端，每个类的样本量
            for i in range(self.args.num_classes):
                T_c_k[i] = 0

            total_D = 0  # 总样本量
            D_kc = []  # 各个客户端的样本类分布情况
            dks = []  # k个客户端的数据分布与均匀分布之间的欧几里得距离
            nks = []  # k个客户端的总样本数量nk
            pks = []  # k个客户端的权重pk
            for idx in idxs_users:
                nk, class_dict = self.LocalModels[idx].get_nk_dk()
                nks.append(nk)

                ##计算第idx个客户端的数据分布
                D_kc_idx = []
                for i in range(len(class_dict)):
                    T_c_k[i] += class_dict[i]
                    D_kc_idx.append(
                        class_dict[i] / (nk + 1e-8)
                    )  ### 防止客户端数据集数量为0
                D_kc.append(D_kc_idx)
                total_D += nk

            ### 原文中，T_c是1/C，均匀分布的概率列表
            T_c = [1 / self.args.num_classes for i in range(self.args.num_classes)]
            # print("===============T_c", T_c)

            # print("===========T_c",T_c)
            # # print("===========T_c_k",T_c_k)
            # print("===========D_kc",D_kc)
            # print("===========total_D",total_D)

            ##计算每个用户的数据分布与均匀分布之间的欧几里得距离
            for idx in idxs_users:
                tmp_a = 0
                for i in range(self.args.num_classes):
                    tmp_a += (D_kc[idx][i] - T_c[i]) ** 2
                dk = tmp_a**0.5
                dks.append(dk)

            # print("===========dks",dks)

            ## 计算每个客户端的权重
            param_a = 0.2
            param_b = 0.2
            fenmu = 0
            fenzi = []
            for idx in idxs_users:
                tmp_a = nks[idx] - param_a * dks[idx] + param_b
                tmp_a = max(0, tmp_a)  # relu激活
                fenzi.append(tmp_a)
                fenmu += tmp_a

            for idx in idxs_users:
                pks.append(fenzi[idx] / fenmu)

            # print("===========pks",pks)
            ###################################################################################################################################

            local_features_l = []
            local_soft_predictions_l = []
            # 对每个客户端生成原型特征和平均软预测，类型：List[Dict[int, torch.Tensor]]
            for idx in idxs_users:
                local_features, local_soft_predictions = self.LocalModels[
                    idx
                ].generate_knowledge(temp=self.args.temp)
                local_features_l.append(local_features)
                del local_features
                local_soft_predictions_l.append(local_soft_predictions)
                del local_soft_predictions

            gc.collect()  # 垃圾回收

            ### 第1轮，计算global_features，和global_soft_prediction，直接对客户端特征和软预测取平均
            if epoch == 0:
                ### 计算global_features
                ### 聚合本地特征以形成全局特征
                global_features = {key: 0 for key in range(self.args.num_classes)}
                for idx in idxs_users:
                    for key, value in local_features_l[idx].items():
                        ## 判断是否是torch.Tensor类型
                        if isinstance(global_features[key], torch.Tensor):
                            global_features[key] += value[0] / len(idxs_users)
                        else:
                            global_features[key] = value[0] / len(idxs_users)

                # print("========global_features========", global_features)

                ### 计算global_soft_prediction
                global_soft_prediction = {
                    key: 0 for key in range(self.args.num_classes)
                }
                for idx in idxs_users:
                    for key, value in local_soft_predictions_l[idx].items():
                        if isinstance(global_soft_prediction[key], torch.Tensor):
                            global_soft_prediction[key] += value[0] / len(idxs_users)
                        else:
                            global_soft_prediction[key] = value[0] / len(idxs_users)

            ### 从第2轮开始，用户根据第一轮得到的global_features和global_soft_prediction，计算自己的d_k_c_features，d_k_c_soft_predictions
            ### 通过计算每个客户端在​​每个类别​​上的特征和预测分布与全局模型的差异（d_k_c），动态调整客户端在聚合时的权重（pk_users_cls），实现​​类别感知的联邦聚合
            if epoch > 0:
                d_k_c_features_users = (
                    []
                )  # 对于特征，每个用户有10个权重，每个类一个权重
                d_k_c_soft_predictions_users = (
                    []
                )  # 对于软标签，每个用户有10个权重，每个类一个权重

                ### 计算每个用户的“dk”（每个客户端每个类别的KL散度差异）, 每个“dk”包含类数量个dk
                for idx in idxs_users:
                    d_k_c_features = []  # 对于特征，每个用户有10个权重，每个类一个权重
                    d_k_c_soft_predictions = (
                        []
                    )  # 对于软标签，每个用户有10个权重，每个类一个权重

                    ### 计算当前轮的特征和上一轮的全局特征的 l1 or l2范数
                    for cls in range(self.args.num_classes):
                        tmp_aa = 0
                        if local_features_l[idx].get(cls) is not None:
                            # tmp_aa = torch.norm(local_features_l[idx][cls][0] - global_features[cls][0], p=2) # l2范数
                            # tmp_aa = torch.norm(local_features_l[idx][cls][0] - global_features[cls][0], p=1) # l1范数
                            tmp_aa = F.kl_div(
                                F.log_softmax(local_features_l[idx][cls][0]),
                                F.softmax(global_features[cls][0]),
                            )  # KL散度
                        d_k_c_features.append(tmp_aa)
                    d_k_c_features_users.append(d_k_c_features)

                    ### 计算当前轮的软标签和上一轮的全局软标签的 l1 or l2范数
                    for cls in range(self.args.num_classes):
                        tmp_aa = 0
                        if local_soft_predictions_l[idx].get(cls) is not None:
                            # tmp_aa = torch.norm(local_soft_predictions_l[idx][cls][0] - global_soft_prediction[cls][0], p=2) # l2范数
                            # tmp_a = torch.norm(local_soft_predictions_l[idx][cls][0] - global_soft_prediction[cls][0], p=1) # l1范数
                            tmp_aa = F.kl_div(
                                F.log_softmax(local_soft_predictions_l[idx][cls][0]),
                                F.softmax(global_soft_prediction[cls][0]),
                            )  # KL散度
                        d_k_c_soft_predictions.append(tmp_aa)
                    ##原本是添加d_k_c_features，我改成了d_k_c_soft_predictions
                    d_k_c_soft_predictions_users.append(d_k_c_soft_predictions)

                param_a = 0.4  ###调参
                param_b = 0.2  ###调参

                fenzi_cls_users = []
                fenmu_cls_users = []

                ### 计算每个类的“pk”, 每个“pk”包含 用户 数量个pk
                for cls in range(self.args.num_classes):
                    fenzi_cls = []  ##本来在循环外部的，我移到这层循环里面了
                    fenmu_cls = 0
                    ### 计算特征的pk
                    for idx in idxs_users:
                        tmp_a = (
                            nks[idx]
                            - param_a * d_k_c_features_users[idx][cls]
                            + param_b
                        )
                        tmp_a = max(0, tmp_a)  # relu激活
                        fenzi_cls.append(tmp_a)
                        fenmu_cls += tmp_a
                    fenzi_cls_users.append(fenzi_cls)
                    fenmu_cls_users.append(fenmu_cls)

                pk_users_cls = []
                for cls in range(self.args.num_classes):
                    pk_users = []
                    for idx in idxs_users:
                        # print("==========fenzi_cls_users============", fenzi_cls_users.size())
                        pk_cls_idx = fenzi_cls_users[cls][idx] / (
                            fenmu_cls_users[cls] + 1e-8
                        )  # 在第cls类中，用户idx的第cls类的pk
                        pk_users.append(pk_cls_idx)  # N个用户的第cls类的pk
                    pk_users_cls.append(
                        pk_users
                    )  # [第1个类N个用户的pk,..., 第C个类N个用户的pk]

                ### 根据pk_users_cls计算本轮的全局特征和全局软标签
                ### 计算新的global_features
                # 原全局特征聚合方式（假设每个客户端每个类别仅贡献1个原型）
                # global_features = {key: 0 for key in range(self.args.num_classes)}
                # for idx in idxs_users:
                #     for key, value in local_features_l[idx].items():
                #         if isinstance(global_features[key], torch.Tensor):
                #             global_features[key] += value[0] * pk_users_cls[key][idx]
                #         else:
                #             global_features[key] = value[0] * pk_users_cls[key][idx]
                # 修改为多原型聚合
                global_features = defaultdict(list)
                for idx in idxs_users:
                    for key, prototypes in local_features_l[
                        idx
                    ].items():  # prototypes 是列表
                        weight = pk_users_cls[key][idx]
                        # 加权聚合所有原型
                        for proto in prototypes:
                            global_features[key].append(proto * weight)
                        # print(
                        #     "global_features[key]'s type:", type(global_features[key])
                        # )

                ### 计算新的global_soft_prediction
                global_soft_prediction = {
                    key: 0 for key in range(self.args.num_classes)
                }
                for idx in idxs_users:
                    for key, value in local_soft_predictions_l[idx].items():
                        if isinstance(global_soft_prediction[key], torch.Tensor):
                            global_soft_prediction[key] += (
                                value[0] * pk_users_cls[key][idx]
                            )
                        else:
                            global_soft_prediction[key] = (
                                value[0] * pk_users_cls[key][idx]
                            )

                ### 修正global_features和global_soft_prediction的结构
                # for key, value in global_features.items():
                #     global_features[key] = [global_features[key]]
                # print("global_features[key]'s type", type(global_features[key]))
                # print("global_features[key][0]'s type", type(global_features[key][0]))
                for key, value in global_soft_prediction.items():
                    global_soft_prediction[key] = [global_soft_prediction[key]]

            # ############################ ： 这里是给特征和软标签做pk加权的地方
            # # 初始化存储加权总和的字典
            # weighted_local_features = {}

            # # 遍历所有的字典
            # iii = 0
            # for d in local_features_l:
            #     # 遍历当前字典的所有键值对
            #     for key, value in d.items():
            #         # print("=====key, value======",key, value)
            #         # 假设权重为1，如果有权重，这里可以修改相应的权重
            #         weight = pks[iii]
            #         # 是序列，将权重乘以序列中的每个值
            #         weighted_values = [v * weight for v in value]
            #         # 将当前键的加权值加到对应的加权总和上
            #         weighted_local_features[key] = weighted_values
            #     iii += 1

            # global_features.update(weighted_local_features)

            # # 初始化存储加权总和的字典
            # weighted_global_soft_prediction = {}

            # # 遍历所有的字典
            # iii = 0
            # for d in local_soft_predictions_l:
            #     # 遍历当前字典的所有键值对
            #     for key, value in d.items():
            #         # 假设权重为1，如果有权重，这里可以修改相应的权重
            #         weight = pks[iii]
            #         # 是序列，将权重乘以序列中的每个值
            #         weighted_values = [v * weight for v in value]
            #         # 将当前键的加权值加到对应的加权总和上
            #         weighted_global_soft_prediction[key] = weighted_values
            #     iii += 1

            # global_soft_prediction.update(weighted_global_soft_prediction)

            for idx in idxs_users:
                if self.args.upload_model == True:
                    self.LocalModels[idx].load_model(global_weights)
                if epoch < 1:
                    w, loss = self.LocalModels[idx].update_weights(global_round=epoch)
                    local_losses.append(copy.deepcopy(loss))
                    local_weights.append(copy.deepcopy(w))
                    acc = self.LocalModels[idx].test_accuracy()
                    test_accuracy += acc

                else:
                    prev_models = []
                    for model_group in old_nets_pool:
                        if idx in model_group:
                            prev_models.append(model_group[idx])
                    w, loss = self.LocalModels[idx].update_weights_PFL_DKD(
                        global_round=epoch,
                        global_features=global_features,
                        global_soft_prediction=global_soft_prediction,
                        prev_models=prev_models,
                        lam=self.args.lam,
                        gamma=self.args.gamma,
                        alpha=self.args.alpha,
                        temp=self.args.temp,
                    )
                    local_losses.append(copy.deepcopy(loss))
                    local_weights.append(copy.deepcopy(w))
                    acc = self.LocalModels[idx].test_accuracy()
                    test_accuracy += acc

            ########################################################
            if self.args.per_attackers == 0:
                global_weights = average_weights_pks(local_weights, pks)
            else:
                # 下面是添加了attack & defense的代码
                # 展平所有客户端参数
                user_updates = []
                for client_weights in local_weights:
                    params = []
                    for name, param in client_weights.items():
                        params.append(param.view(-1).to(self.device))  # 确保设备一致
                    user_updates.append(torch.cat(params))
                user_updates = torch.stack(user_updates)

                # 应用全知识修剪攻击
                f = math.floor(
                    self.args.per_attackers * len(idxs_users)
                )  # 从参数获取攻击者数量
                user_updates = full_trim(user_updates, f)

                # 重构模型参数字典
                new_local_weights = []
                global_state_dict = self.global_model.state_dict()
                for flat_params in user_updates:
                    client_weights = {}
                    start_idx = 0
                    for name, param in global_state_dict.items():
                        param_size = param.numel()
                        end_idx = start_idx + param_size
                        client_weights[name] = (
                            flat_params[start_idx:end_idx]
                            .view_as(param)
                            .to(self.device)
                        )
                        start_idx = end_idx
                    new_local_weights.append(client_weights)
                local_weights = new_local_weights

                # 动态防御聚合
                if self.args.defense:
                    # 计算参数相似度
                    reference = torch.mean(user_updates, dim=0)
                    distances = [
                        torch.norm(update - reference, p=2) for update in user_updates
                    ]
                    sorted_indices = torch.argsort(torch.tensor(distances))

                    # 去除离群客户端（前f和后f）
                    start_idx = f
                    end_idx = len(user_updates) - f
                    if start_idx >= end_idx:  # 边界处理
                        selected_indices = sorted_indices[
                            len(user_updates) // 2 : len(user_updates) // 2 + 1
                        ]
                    else:
                        selected_indices = sorted_indices[start_idx:end_idx]

                    # 调整权重分布
                    selected_weights = [local_weights[i] for i in selected_indices]
                    selected_pks = [pks[i] for i in selected_indices]
                    total_weight = sum(selected_pks) + 1e-8
                    adjusted_pks = [w / total_weight for w in selected_pks]

                    # 执行加权聚合
                    global_weights = average_weights_pks(selected_weights, adjusted_pks)
                else:
                    global_weights = average_weights_pks(local_weights, pks)
            ##############################################################

            # global_weights = average_weights(local_weights) # 原代码

            self.global_model.load_state_dict(global_weights)

            # ================= 维护历史模型池 =================
            if len(old_nets_pool) < self.args.model_buffer_size:
                # 添加新模型组到池中
                current_models = {
                    idx: copy.deepcopy(self.LocalModels[idx].model)
                    for idx in idxs_users
                }
                # 冻结参数并移至CPU
                for _, model in current_models.items():
                    model.eval()
                    for param in model.parameters():
                        param.requires_grad = False
                    model.to("cpu")
                old_nets_pool.append(current_models)
            else:
                # FIFO策略更新
                if self.args.pool_option == "FIFO":
                    del old_nets_pool[0]  # 移除最旧模型组
                    # 添加当前轮模型组
                    current_models = {
                        idx: copy.deepcopy(self.LocalModels[idx].model)
                        for idx in idxs_users
                    }
                    for _, model in current_models.items():
                        model.to("cpu")
                        model.eval()
                        for param in model.parameters():
                            param.requires_grad = False
                    old_nets_pool.append(current_models)

            loss_avg = sum(local_losses) / len(local_losses)
            train_loss.append(loss_avg)
            print("average loss:  ", loss_avg)
            print("average local test accuracy:", test_accuracy / self.args.num_clients)
            self.logger.add_scalar(
                "average local test accuracy",
                test_accuracy / self.args.num_clients,
                epoch,
            )
            print("global test accuracy: ", self.global_test_accuracy())
            self.logger.add_scalar(
                "global test accuracy", self.global_test_accuracy(), epoch
            )

        print("Training is completed.")
        end_time = time.time()
        print("running time: {} s ".format(end_time - start_time))
        reporter.report()
