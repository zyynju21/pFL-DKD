from torch.utils.data import Dataset
import torch
import copy
from utils import Accuracy
from multiprocessing import Process, freeze_support  # add by myself


class Server(object):
    def __init__(
        self,
        args,
        global_model,
        Loaders_train,
        Loaders_local_test,
        Loader_global_test,
        logger,
        device,
    ):
        self.global_model = global_model
        self.args = args
        self.Loaders_train = Loaders_train
        self.Loaders_local_test = Loaders_local_test
        self.global_testloader = Loader_global_test
        self.logger = logger
        self.device = device
        self.LocalModels = []

    def global_test_accuracy(self):
        self.global_model.eval()
        accuracy = 0
        cnt = 0
        # freeze_support()  # add by myself
        for batch_idx, (X, y) in enumerate(self.global_testloader):
            X = X.to(self.device)
            y = y.to(self.device)
            _, p, _ = self.global_model(X)
            ## 通过找到每个样本预测概率分布中的最大值索引来获取预测类别
            y_pred = p.argmax(1)
            accuracy += Accuracy(y, y_pred)
            cnt += 1
        return accuracy / cnt

    def Save_CheckPoint(self, save_path):
        torch.save(self.global_model.state_dict(), save_path)
