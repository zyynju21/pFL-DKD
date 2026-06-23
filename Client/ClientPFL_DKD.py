import numpy as np
import torch
import scipy
import random
from torch.utils.data import Dataset
import torch
import copy
import torch.nn as nn
from sklearn.cluster import KMeans
import torch.optim as optim
import torch.nn.functional as F
from utils import Accuracy, soft_predict
from Client.ClientBase import Client
import gc
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import warnings
from sklearn.exceptions import ConvergenceWarning
from collections import defaultdict


class ClientPFL_DKD(Client):
    """
    This class is for train the local model with input global model(copied) and output the updated weight
    args: argument
    Loader_train,Loader_val,Loaders_test: input for training and inference
    user: the index of local model
    idxs: the index for data of this local model
    logger: log the loss and the process
    """

    def __init__(
        self,
        args,
        model,
        Loader_train,
        loader_test,
        idx,
        logger,
        code_length,
        num_classes,
        device,
    ):
        super().__init__(
            args,
            model,
            Loader_train,
            loader_test,
            idx,
            logger,
            code_length,
            num_classes,
            device,
        )

    def update_weights(self, global_round):
        self.model.to(self.device)
        self.model.train()
        epoch_loss = []
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=self.args.lr_sh_rate, gamma=0.5
        )
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (X, y) in enumerate(self.trainloader):
                X = X.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                _, p, _ = self.model(X)
                loss = self.ce(p, y)
                loss.backward()
                ## 是否进行梯度裁剪
                if self.args.clip_grad != None:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.args.clip_grad
                    )
                optimizer.step()

                if batch_idx % 10 == 0:
                    print(
                        "| Global Round : {} | Client: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                            global_round,
                            self.idx,
                            iter,
                            batch_idx * len(X),
                            len(self.trainloader.dataset),
                            100.0 * batch_idx / len(self.trainloader),
                            loss.item(),
                        )
                    )
                self.logger.add_scalar("loss", loss.item())
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / (len(batch_loss) + 1e-8))  ### fungi
        ## 返回更新后的模型权重（通过 state_dict() 获取）和所有epoch的平均损失
        return self.model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    def update_weights_PFL_DKD(
        self,
        global_features,
        global_soft_prediction,
        prev_models,
        lam,
        gamma,
        alpha,
        temp,
        global_round,
    ):
        self.model.to(self.device)
        self.model.train()
        epoch_loss = []
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=self.args.lr_sh_rate, gamma=0.5
        )
        cos = torch.nn.CosineSimilarity(dim=1)
        tensor_global_features = self.dict_to_tensor(global_features).to(self.device)
        tensor_global_soft_prediction = self.dict_to_tensor(global_soft_prediction).to(
            self.device
        )
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (X, y) in enumerate(self.trainloader):
                X = X.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                F, Z, shallow_z = self.model(X)  ## 前向传播，获取特征 F 和输出 Z
                Z_help = self.model.classifier(tensor_global_features)
                Q_help = soft_predict(Z_help, temp).to(self.device)
                loss1 = self.ce(Z, y)
                target_features = copy.deepcopy(F.data)

                ## 用对应的全局特征替换目标特征
                for i in range(y.shape[0]):
                    if int(y[i]) in global_features.keys():
                        target_features[i] = global_features[int(y[i])][0].data

                target_features = target_features.to(self.device)

                pro2 = tensor_global_features[
                    y.long()
                ]  # 维度从[10,32]->[batch_size,32]

                # 计算正样本相似度 (shallow_z和pro2维度均为[batch_size,32])
                posi = cos(shallow_z, pro2)
                logits = posi.reshape(-1, 1)  # 维度[batch_size,1]

                # 遍历历史模型计算负样本相似度
                for prev_model in prev_models:
                    prev_model.to(self.device)
                    with torch.no_grad():  # 不计算历史模型梯度
                        _, _, pro3 = prev_model(X)  # 假设模型结构一致，取第三个返回值
                    # 计算负样本相似度 (shallow_z和pro3维度均为[batch_size,32])
                    nega = cos(shallow_z, pro3)
                    logits = torch.cat((logits, nega.reshape(-1, 1)), dim=1)  # 列拼接
                    prev_model.to("cpu")  # 显存优化

                # 应用温度系数
                logits = logits / temp
                # 生成标签 (所有正样本都在第一列)
                labels = torch.zeros(X.size(0)).to(self.device).long()

                if len(global_features) == 0:
                    loss2 = 0 * loss1
                    loss3 = 0 * loss1
                    loss4 = 0 * loss1
                else:
                    loss2 = self.kld(
                        Q_help.log(), tensor_global_soft_prediction
                    )  ## 对齐预测
                    loss3 = self.mse(F, target_features)  ## 对齐特征
                    loss4 = self.ce(logits, labels)  ## 对齐预测

                loss = loss1 + gamma * loss2 + lam * loss3 + alpha * loss4
                loss.backward()
                if self.args.clip_grad != None:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.args.clip_grad
                    )
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.1)
                optimizer.step()
                if batch_idx % 10 == 0:
                    print(
                        "| Global Round : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss1: {:.6f} Loss2: {:.6f}  Loss3: {:.6f}  Loss4: {:.6f} ".format(
                            global_round,
                            iter,
                            batch_idx * len(X),
                            len(self.trainloader.dataset),
                            100.0 * batch_idx / len(self.trainloader),
                            loss1.item(),
                            loss2.item(),
                            loss3.item(),
                            loss4.item(),
                        )
                    )
                self.logger.add_scalar("loss", loss.item())
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / (len(batch_loss) + 1e-8))
            scheduler.step()

        return self.model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    ###########################################################################################################################
    ### fungi:
    def update_weights_GMKD_DAT(
        self,
        global_features,
        global_soft_prediction,
        lam,
        gamma,
        temp,
        global_round,
        pk,
    ):
        self.model.to(self.device)
        self.model.train()
        epoch_loss = []
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=self.args.lr_sh_rate, gamma=0.5
        )
        tensor_global_features = self.dict_to_tensor(global_features).to(self.device)
        tensor_global_soft_prediction = self.dict_to_tensor(global_soft_prediction).to(
            self.device
        )
        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (X, y) in enumerate(self.trainloader):
                X = X.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                F, Z, shallow_z = self.model(X)
                Z_help = self.model.classifier(tensor_global_features)
                Q_help = soft_predict(Z_help, temp).to(self.device)
                loss1 = self.ce(Z, y)
                target_features = copy.deepcopy(F.data)

                for i in range(y.shape[0]):
                    if int(y[i]) in global_features.keys():
                        target_features[i] = global_features[int(y[i])][0].data

                target_features = target_features.to(self.device)
                if len(global_features) == 0:
                    loss2 = 0 * loss1
                    loss3 = 0 * loss1
                else:
                    loss2 = self.kld(Q_help.log(), tensor_global_soft_prediction)
                    loss3 = self.mse(F, target_features)
                loss = loss1 + lam * loss2 + gamma * loss3
                loss.backward()
                if self.args.clip_grad != None:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=self.args.clip_grad
                    )
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.1)
                optimizer.step()
                if batch_idx % 10 == 0:
                    print(
                        "| Global Round : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss1: {:.6f} Loss2: {:.6f}  Loss3: {:.6f} ".format(
                            global_round,
                            iter,
                            batch_idx * len(X),
                            len(self.trainloader.dataset),
                            100.0 * batch_idx / len(self.trainloader),
                            loss1.item(),
                            loss2.item(),
                            loss3.item(),
                        )
                    )
                self.logger.add_scalar("loss", loss.item())
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        return self.model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    ###########################################################################################################################

    # generate knowledge for FedDFKD
    def generate_knowledge(self, temp):
        self.model.to(self.device)
        self.model.eval()
        local_features = {}
        local_soft_prediction = {}
        num_classes = self.model.num_classes
        features = [torch.zeros(self.code_length).to(self.device)] * num_classes
        soft_predictions = [torch.zeros(num_classes).to(self.device)] * num_classes
        count = [0] * num_classes
        for batch_idx, (X, y) in enumerate(self.trainloader):
            X = X.to(self.device)
            y = y  # 标签（类型：torch.Tensor，形状：[batch_size]）
            F, Z, shallow_z = self.model(
                X
            )  # 前向传播，F为特征（形状：[batch_size, code_length]），Z为分类输出（形状：[batch_size, num_classes]）
            Q = soft_predict(Z, temp).to(
                self.device
            )  # 对Z进行温度缩放得到软预测Q（形状：[batch_size, num_classes]）
            m = y.shape[0]

            # 遍历每一个样本
            for i in range(len(y)):
                if y[i].item() in local_features:
                    # F[i, :]表示第 i 行的所有元素
                    local_features[y[i].item()].append(F[i, :])
                    local_soft_prediction[y[i].item()].append(Q[i, :])
                else:
                    local_features[y[i].item()] = [F[i, :]]
                    local_soft_prediction[y[i].item()] = [Q[i, :]]
            del X
            del y
            del F
            del Z
            del Q
            gc.collect()

        features, soft_predictions = self.local_CKF_aggregation(
            local_features, local_soft_prediction, std=self.args.std
        )

        return (features, soft_predictions)

    def local_CKF_aggregation(self, local_features, local_soft_prediction, std):
        """
        特征标准化：使用 StandardScaler 对特征进行标准化。
        GMM聚类: 通过高斯混合模型(GMM)选择最佳聚类数，生成加权均值作为原型特征。
        添加噪声：在原型特征上添加高斯噪声以增强鲁棒性。
        软预测平均：对同一类别的软预测取平均。
        """
        agg_local_features = {}
        agg_local_soft_prediction = {}
        feature_noise = std * torch.randn(self.args.code_len, device=self.device)
        scaler = StandardScaler()

        for label, features in local_features.items():
            # 将特征列表转为NumPy数组（形状：[N, D]，N为样本数，D为特征维度（code_length））
            features_stack = torch.stack(features).detach().cpu().numpy()
            # 标准化特征（按列归一化）
            features_normalized = scaler.fit_transform(features_stack)

            # 若样本数≥2，使用GMM选择最佳聚类数
            if len(features) >= 2:
                best_gmm, lowest_bic = None, np.inf
                n_components_range = range(1, min(len(features), 6) + 1)
                for n_components in n_components_range:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", ConvergenceWarning)
                        try:
                            gmm = GaussianMixture(
                                n_components=n_components,  ## GMM的个数
                                covariance_type="full",  ## 每个分量有各自不同的标准协方差矩阵
                                random_state=42,  ## 随机数发生器
                            )
                            gmm.fit(features_normalized)  # 拟合GMM模型
                            # 计算BIC值（贝叶斯信息准则，值越小模型越好）
                            bic = gmm.bic(features_normalized)
                            if bic < lowest_bic:
                                best_gmm = gmm
                                lowest_bic = bic
                        except ValueError as e:
                            print(f"Warning: {e}")

                # 生成原型特征
                if best_gmm is not None:
                    ## 计算加权均值，权重在训练时自动计算
                    weighted_means = np.dot(best_gmm.weights_, best_gmm.means_)
                    prototype_feature = torch.tensor(
                        weighted_means, dtype=torch.float32, device=self.device
                    ).view(
                        features[0].shape
                    )  # 调整形状与原始特征一致
                else:
                    ##  # 若GMM失败，直接计算归一化特征的平均值
                    mean_feature = np.mean(features_normalized, axis=0)
                    prototype_feature = torch.tensor(
                        mean_feature, dtype=torch.float32, device=self.device
                    ).view(features[0].shape)
            else:
                prototype_feature = torch.tensor(
                    features_normalized[0], dtype=torch.float32, device=self.device
                ).view(features[0].shape)

            # 添加高斯噪声到原型特征
            feature_noise = std * torch.randn_like(prototype_feature)
            agg_local_features[label] = [prototype_feature + feature_noise]

        #  聚合软预测（直接取平均）
        for label, soft_prediction in local_soft_prediction.items():
            if len(soft_prediction) > 1:
                soft = (sum(soft_prediction) / len(soft_prediction)).data
            else:
                soft = soft_prediction[0].data
            agg_local_soft_prediction[label] = [soft]

        return agg_local_features, agg_local_soft_prediction

    def dict_to_tensor(self, dic):
        lit = []
        for key, tensor in dic.items():
            lit.append(tensor[0])
        lit = torch.stack(lit)
        return lit

    #########################################################################################
    ### fungi:
    ##  返回总样本数量和每个类别的样本数量
    def get_nk_dk(self):
        # nk = len(self.trainloader.dataset)

        class_dict = {}

        # 使用循环来初始化字典中每个键的值为0
        for i in range(self.args.num_classes):
            class_dict[i] = 0

        for batch_idx, (X, y) in enumerate(self.trainloader):
            for i in range(len(y)):
                class_dict[y[i].item()] += 1

        nk = 0
        for i in range(self.args.num_classes):
            nk += class_dict[i]

        return nk, class_dict

    #########################################################################################
