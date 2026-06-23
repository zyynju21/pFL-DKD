import torch
import copy


def Accuracy(y, y_predict):
    leng = len(y)
    miss = 0
    for i in range(leng):
        if not y[i] == y_predict[i]:
            miss += 1
    return (leng - miss) / leng


## 计算给定矩阵 Z 的软化概率分布（softmax）
def soft_predict(Z, temp):
    m, n = Z.shape  # 获取输入矩阵 Z 的形状：m 行是样本数，n 列是类别数
    Q = torch.zeros(m, n)
    # 对 Z 的每个元素除以 temp 后取指数，按行求和
    Z_sum = torch.sum(torch.exp(Z / temp), dim=1)
    for i in range(n):
        Q[:, i] = torch.exp(Z[:, i] / temp) / Z_sum  # 计算第 i 类的概率，按行归一化
    return Q


def average_weights(w):
    """
    average the weights from all local models
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


############################################################
### fungi:
def average_weights_pks(w, pks):
    """
    average the weights from all local models
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        w_avg[key] = pks[0] * w_avg[key]

    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += pks[i] * w[i][key]
        # w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


############################################################


#   全知识剪裁攻击
def full_trim(v, f):
    """
    Full-knowledge Trim attack. w.l.o.g., we assume the first f worker devices are compromised.
    v: the list of squeezed gradients
    f: the number of compromised worker devices
    """
    vi_shape = v[0].unsqueeze(0).T.shape
    v_tran = v.T

    maximum_dim = torch.max(v_tran, dim=1)
    maximum_dim = maximum_dim[0].reshape(vi_shape)
    minimum_dim = torch.min(v_tran, dim=1)
    minimum_dim = minimum_dim[0].reshape(vi_shape)
    direction = torch.sign(torch.sum(v_tran, dim=-1, keepdims=True))
    directed_dim = (direction > 0) * minimum_dim + (direction < 0) * maximum_dim

    for i in range(f):
        random_12 = 2
        #         random_12 = random.randint(0,9)
        tmp = directed_dim * (
            (direction * directed_dim > 0) / random_12
            + (direction * directed_dim < 0) * random_12
        )
        tmp = tmp.squeeze()
        # tmp = torch.FloatTensor(tmp.shape).uniform_(-1, 1)
        # tmp = torch.FloatTensor(tmp.shape).uniform_(minimum_dim, maximum_dim)
        v[i] = tmp
        # v[i] = 1 * torch.rand_like(tmp)
        # v[i] = tmp*0
    return v


#   计算经过修剪（trimmed）的均值
def tr_mean(all_updates, n_attackers):
    sorted_updates = torch.sort(all_updates, 0)[0]
    out = (
        torch.mean(sorted_updates[n_attackers:-n_attackers], 0)
        if n_attackers
        else torch.mean(sorted_updates, 0)
    )
    return out
