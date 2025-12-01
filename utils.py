import csv
import torch
import random
import numpy as np
from opt import args
from sklearn import metrics
from munkres import Munkres
from kmeans_gpu import kmeans
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.metrics.cluster import normalized_mutual_info_score as nmi_score
import pickle
from scipy import sparse
from sklearn.preprocessing import normalize

def cluster_acc(y_true, y_pred):
    """
    calculate clustering acc and f1-score
    Args:
        y_true: the ground truth
        y_pred: the clustering id

    Returns: acc and f1-score
    """
    # 确保输入是numpy数组，并断开梯度连接
    if isinstance(y_true, torch.Tensor):
        if y_true.requires_grad:
            y_true = y_true.detach().cpu().numpy()
        else:
            y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        if y_pred.requires_grad:
            y_pred = y_pred.detach().cpu().numpy()
        else:
            y_pred = y_pred.cpu().numpy()
    
    y_true = y_true - np.min(y_true)
    l1 = list(set(y_true))
    num_class1 = len(l1)
    l2 = list(set(y_pred))
    num_class2 = len(l2)
    ind = 0
    if num_class1 != num_class2:
        for i in l1:
            if i in l2:
                pass
            else:
                y_pred[ind] = i
                ind += 1
    l2 = list(set(y_pred))
    numclass2 = len(l2)
    if num_class1 != numclass2:
        print('error')
        return
    cost = np.zeros((num_class1, numclass2), dtype=int)
    for i, c1 in enumerate(l1):
        mps = [i1 for i1, e1 in enumerate(y_true) if e1 == c1]
        for j, c2 in enumerate(l2):
            mps_d = [i1 for i1 in mps if y_pred[i1] == c2]
            cost[i][j] = len(mps_d)
    m = Munkres()
    cost = cost.__neg__().tolist()
    indexes = m.compute(cost)
    new_predict = np.zeros(len(y_pred))
    for i, c in enumerate(l1):
        c2 = l2[indexes[i][1]]
        ai = [ind for ind, elm in enumerate(y_pred) if elm == c2]
        new_predict[ai] = c
    acc = metrics.accuracy_score(y_true, new_predict)
    f1_macro = metrics.f1_score(y_true, new_predict, average='macro')
    return acc, f1_macro

def eva(y_true, y_pred, show_details=True):
    """
    evaluate the clustering performance
    Args:
        y_true: the ground truth
        y_pred: the predicted label
        show_details: if print the details
    Returns: None
    """
    # 确保输入是numpy数组，并断开梯度连接
    if isinstance(y_true, torch.Tensor):
        if y_true.requires_grad:
            y_true = y_true.detach().cpu().numpy()
        else:
            y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        if y_pred.requires_grad:
            y_pred = y_pred.detach().cpu().numpy()
        else:
            y_pred = y_pred.cpu().numpy()
    
    acc, f1 = cluster_acc(y_true, y_pred)
    nmi = nmi_score(y_true, y_pred, average_method='arithmetic')
    ari = ari_score(y_true, y_pred)
    if show_details:
        print(':acc {:.4f}'.format(acc), ', nmi {:.4f}'.format(nmi), ', ari {:.4f}'.format(ari),
              ', f1 {:.4f}'.format(f1))
    return acc, nmi, ari, f1

def load_graph_data(dataset_name, show_details=False, is_hypergraph=False):
    """
    load graph data
    :param dataset_name: the name of the dataset
    :param show_details: if show the details of dataset
    - dataset name
    - features' shape
    - labels' shape
    - adj shape
    - edge num
    - category num
    - category distribution
    :return: the features, labels and adj, node_num, cluster number
    """
    if is_hypergraph:
        return load_hypergraph_data(dataset_name, show_details)
    
    load_path = "dataset/" + dataset_name + "/" + dataset_name
    feat = np.load(load_path+"_feat.npy", allow_pickle=True)
    label = np.load(load_path+"_label.npy", allow_pickle=True)
    adj = np.load(load_path+"_adj.npy", allow_pickle=True)
    cluster_num = len(np.unique(label))
    node_num = feat.shape[0]
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print("dataset name:   ", dataset_name)
        print("feature shape:  ", feat.shape)
        print("label shape:    ", label.shape)
        print("adj shape:      ", adj.shape)
        print("undirected edge num:   ", int(np.nonzero(adj)[0].shape[0]/2))
        print("category num:          ", max(label)-min(label)+1)
        print("category distribution: ")
        for i in range(max(label)+1):
            print("label", i, end=":")
            print(len(label[np.where(label == i)]))
        print("++++++++++++++++++++++++++++++")

    if args.n_input != -1:
        pca = PCA(n_components=args.n_input)
        feat = pca.fit_transform(feat)

    return feat, label, torch.tensor(adj).float(), node_num, cluster_num


def load_hypergraph_pickle(dataset_name):
    """
    加载pickle格式的超图数据
    """
    import os
    
    # 根据你的实际文件位置修改路径
    data_path = f"dataset/{dataset_name}"
    
    feature_file = f"{data_path}/features.pickle"
    label_file = f"{data_path}/labels.pickle"
    hypergraph_file = f"{data_path}/hypergraph.pickle"
    
    print(f"加载数据路径: {data_path}")
    print(f"特征文件: {os.path.abspath(feature_file)}")
    print(f"标签文件: {os.path.abspath(label_file)}")
    print(f"超图文件: {os.path.abspath(hypergraph_file)}")
    
    # 检查文件是否存在
    if not os.path.exists(feature_file):
        raise FileNotFoundError(f"特征文件不存在: {feature_file}")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"标签文件不存在: {label_file}")
    if not os.path.exists(hypergraph_file):
        raise FileNotFoundError(f"超图文件不存在: {hypergraph_file}")
    
    # 加载features
    with open(feature_file, "rb") as f:
        features = pickle.load(f)
    
    # 加载labels
    with open(label_file, "rb") as f:
        labels = pickle.load(f)
    
    # 加载hypergraph
    with open(hypergraph_file, "rb") as f:
        hypergraph = pickle.load(f)
    
    # 详细调试信息
    print(f"成功加载数据:")
    print(f"  特征类型: {type(features)}")
    if hasattr(features, 'shape'):
        print(f"  特征形状: {features.shape}")
    
    print(f"  标签类型: {type(labels)}")
    print(f"  标签长度: {len(labels)}")
    print(f"  前10个标签: {labels[:10]}")
    
    print(f"  超图类型: {type(hypergraph)}")
    if isinstance(hypergraph, dict):
        print(f"  超图键数量: {len(hypergraph.keys())}")
        print(f"  超图键: {list(hypergraph.keys())[:5]}...")  # 显示前5个键
        # 检查字典的值
        first_key = list(hypergraph.keys())[0]
        print(f"  第一个超边示例: {hypergraph[first_key]}")
    elif hasattr(hypergraph, '__len__'):
        print(f"  超图长度: {len(hypergraph)}")
        if len(hypergraph) > 0:
            print(f"  前3个超边: {hypergraph[:3]}")
    
    return features, labels, hypergraph

def hypergraph_to_adjacency_clique_expansion(hypergraph, num_nodes):
    """
    使用团扩展将超图转换为邻接矩阵
    Args:
        hypergraph: 二维列表，每个子列表包含一个超边的节点
        num_nodes: 节点总数
    Returns:
        A: 邻接矩阵 (scipy sparse matrix)
    """
    # 创建邻接矩阵
    A = sparse.lil_matrix((num_nodes, num_nodes))
    
    print(f"开始团扩展转换...")
    print(f"超边数量: {len(hypergraph)}")
    
    edge_size_stats = []
    
    # 对每个超边进行团扩展
    for edge_idx, hyperedge in enumerate(hypergraph):
        if len(hyperedge) > 1:  # 只处理包含多个节点的超边
            edge_size_stats.append(len(hyperedge))
            # 将超边中的所有节点两两相连
            for i in range(len(hyperedge)):
                for j in range(i + 1, len(hyperedge)):
                    node_i, node_j = hyperedge[i], hyperedge[j]
                    # 确保节点索引在有效范围内
                    if 0 <= node_i < num_nodes and 0 <= node_j < num_nodes:
                        A[node_i, node_j] = 1
                        A[node_j, node_i] = 1  # 无向图
    
    print(f"超边大小统计:")
    if edge_size_stats:
        print(f"  平均超边大小: {np.mean(edge_size_stats):.2f}")
        print(f"  最大超边大小: {max(edge_size_stats)}")
        print(f"  最小超边大小: {min(edge_size_stats)}")
    
    # 转换为CSR格式以提高效率
    A = A.tocsr()
    
    print(f"转换完成:")
    print(f"  图中边数: {A.nnz // 2}")  # 除以2因为是无向图
    print(f"  平均度: {A.nnz / num_nodes:.2f}")
    print(f"  密度: {A.nnz / (num_nodes * num_nodes):.6f}")
    
    return A

def load_hypergraph_data(dataset_name, show_details=True):
    """
    加载超图数据并转换为普通图格式
    """
    print(f"加载超图数据集: {dataset_name}")
    
    # 加载pickle数据
    features, labels, hypergraph = load_hypergraph_pickle(dataset_name)
    
    # 处理特征数据 - 修复稀疏矩阵处理
    print(f"\n处理特征数据...")
    if isinstance(features, sparse.csr_matrix):
        print(f"特征是稀疏矩阵，转换为密集numpy数组")
        features = features.toarray()  # 转换为密集数组
        print(f"转换后特征形状: {features.shape}")
    elif isinstance(features, (list, tuple)):
        print(f"特征是列表/元组，尝试转换为numpy数组")
        features = np.array(features)
        print(f"转换后特征形状: {features.shape}")
    elif not isinstance(features, np.ndarray):
        print(f"特征不是numpy数组，类型为: {type(features)}")
        try:
            features = np.array(features)
            print(f"转换后特征形状: {features.shape}")
        except Exception as e:
            print(f"无法转换特征为numpy数组: {e}")
            return None
    
    # 处理标签数据
    print(f"\n处理标签数据...")
    if isinstance(labels, (list, tuple)):
        print(f"标签是列表/元组，尝试转换为numpy数组")
        # 处理numpy.int64对象
        labels_clean = []
        for label in labels:
            if hasattr(label, 'item'):  # numpy标量
                labels_clean.append(label.item())
            else:
                labels_clean.append(label)
        labels = np.array(labels_clean)
        print(f"转换后标签形状: {labels.shape}")
    elif not isinstance(labels, np.ndarray):
        print(f"标签不是numpy数组，类型为: {type(labels)}")
        try:
            labels = np.array(labels)
            print(f"转换后标签形状: {labels.shape}")
        except Exception as e:
            print(f"无法转换标签为numpy数组: {e}")
            return None
    
    # 处理超图数据 - 修复字典格式处理
    print(f"\n处理超图数据...")
    if isinstance(hypergraph, dict):
        print(f"超图是字典格式，转换为列表格式")
        # 将字典的值转换为列表
        hypergraph_list = list(hypergraph.values())
        print(f"转换后超边数量: {len(hypergraph_list)}")
        if len(hypergraph_list) > 0:
            print(f"前3个超边示例: {hypergraph_list[:3]}")
        hypergraph = hypergraph_list
    elif not isinstance(hypergraph, (list, tuple)):
        print(f"超图格式不支持，类型为: {type(hypergraph)}")
        return None
    
    # 检查数据维度
    if len(features.shape) != 2:
        print(f"错误: 特征矩阵应该是二维的，当前维度: {features.shape}")
        return None
    
    if len(labels.shape) != 1:
        print(f"错误: 标签应该是一维的，当前维度: {labels.shape}")
        return None
    
    num_nodes = features.shape[0]
    num_features = features.shape[1]
    num_classes = len(np.unique(labels))
    
    print(f"\n原始超图信息:")
    print(f"  节点数: {num_nodes}")
    print(f"  特征维度: {num_features}")
    print(f"  超边数: {len(hypergraph)}")
    print(f"  类别数: {num_classes}")
    
    # 验证数据一致性
    if len(labels) != num_nodes:
        print(f"错误: 特征和标签的节点数不匹配!")
        print(f"  特征节点数: {num_nodes}")
        print(f"  标签节点数: {len(labels)}")
        return None
    
    # 使用团扩展转换超图为邻接矩阵
    A = hypergraph_to_adjacency_clique_expansion(hypergraph, num_nodes)
    
    # 转换为torch tensors
    X = torch.FloatTensor(features)
    y = torch.LongTensor(labels)
    A = sparse_mx_to_torch_sparse_tensor(A)
    
    if show_details:
        print("++++++++++++++++++++++++++++++")
        print("---details of graph dataset---")
        print("++++++++++++++++++++++++++++++")
        print(f"dataset name:    {dataset_name}")
        print(f"feature shape:   {X.shape}")
        print(f"label shape:     {y.shape}")
        print(f"adj shape:       {A.shape}")
        print(f"undirected edge num:    {A._nnz() // 2}")
        print(f"category num:           {num_classes}")
        print("category distribution:")
        
        unique_labels, counts = torch.unique(y, return_counts=True)
        for label, count in zip(unique_labels, counts):
            print(f"label {label.item()}:{count.item()}")
    
    return X, y, A, num_nodes, num_classes

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """将scipy稀疏矩阵转换为torch稀疏张量"""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    # 使用新的API避免警告
    return torch.sparse_coo_tensor(indices, values, shape, dtype=torch.float32)

def normalize_adj(adj, self_loop=True, symmetry=False):
    """
    normalize the adj matrix
    :param adj: input adj matrix
    :param self_loop: if add the self loop or not
    :param symmetry: symmetry normalize or not
    :return: the normalized adj matrix
    """
    # add the self_loop
    if self_loop:
        adj_tmp = adj + np.eye(adj.shape[0])
    else:
        adj_tmp = adj

    # calculate degree matrix and it's inverse matrix
    d = np.diag(adj_tmp.sum(0))
    d_inv = np.linalg.inv(d)

    # symmetry normalize: D^{-0.5} A D^{-0.5}
    if symmetry:
        sqrt_d_inv = np.sqrt(d_inv)
        norm_adj = np.matmul(np.matmul(sqrt_d_inv, adj_tmp), sqrt_d_inv)

    # non-symmetry normalize: D^{-1} A
    else:
        norm_adj = np.matmul(d_inv, adj_tmp)
    return norm_adj


def setup_seed(seed):
    """
    setup random seed to fix the result
    Args:
        seed: random seed
    Returns: None
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def phi(feature, true_labels, cluster_num):
    # 确保输入是正确的格式，并断开梯度连接
    if isinstance(feature, torch.Tensor):
        if feature.requires_grad:
            feature_np = feature.detach().cpu().numpy()
        else:
            feature_np = feature.cpu().numpy()
    else:
        feature_np = feature
    
    if isinstance(true_labels, torch.Tensor):
        if true_labels.requires_grad:
            true_labels_np = true_labels.detach().cpu().numpy()
        else:
            true_labels_np = true_labels.cpu().numpy()
    else:
        true_labels_np = true_labels
    
    # 使用numpy数组进行聚类，检测可用设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        predict_labels, centers = kmeans(X=torch.tensor(feature_np), num_clusters=cluster_num, distance="euclidean", device=device)
    except Exception as e:
        # 如果CUDA出错，使用CPU
        print(f"CUDA kmeans failed, using CPU: {e}")
        predict_labels, centers = kmeans(X=torch.tensor(feature_np), num_clusters=cluster_num, distance="euclidean", device="cpu")
    
    # 转换为numpy进行评估 - 修复CUDA tensor转换问题
    if hasattr(predict_labels, 'is_cuda') and predict_labels.is_cuda:
        predict_labels_np = predict_labels.cpu().numpy()
    elif isinstance(predict_labels, torch.Tensor):
        predict_labels_np = predict_labels.numpy()
    else:
        predict_labels_np = predict_labels
    
    if hasattr(centers, 'is_cuda') and centers.is_cuda:
        centers_np = centers.cpu().numpy()
    elif isinstance(centers, torch.Tensor):
        centers_np = centers.numpy()
    else:
        centers_np = centers
    
    acc, nmi, ari, f1 = eva(true_labels_np, predict_labels_np, show_details=False)
    return 100 * acc, 100 * nmi, 100 * ari, 100 * f1, predict_labels_np, centers_np


def add_gaussian_noise(X, sigma):
    """Add Gaussian noise to the input."""
    noise = torch.normal(mean=0, std=sigma, size=X.size())
    return X + noise

def apply_random_mask(X, mask_ratio):
    """Apply a random mask to the input."""
    mask = torch.rand(X.shape) > mask_ratio
    return X * mask.float()

def normalize_adj_sparse(adj_sparse, self_loop=True, symmetry=False):
    """
    normalize the sparse adj matrix
    """
    # 转换为密集矩阵进行归一化
    if adj_sparse.is_sparse:
        adj = adj_sparse.to_dense().numpy()
    else:
        adj = adj_sparse.numpy()
    
    # add the self_loop
    if self_loop:
        adj_tmp = adj + np.eye(adj.shape[0])
    else:
        adj_tmp = adj

    # calculate degree matrix and it's inverse matrix
    d = np.diag(adj_tmp.sum(0))
    d_inv = np.linalg.inv(d)

    # symmetry normalize: D^{-0.5} A D^{-0.5}
    if symmetry:
        sqrt_d_inv = np.sqrt(d_inv)
        norm_adj = np.matmul(np.matmul(sqrt_d_inv, adj_tmp), sqrt_d_inv)
    # non-symmetry normalize: D^{-1} A
    else:
        norm_adj = np.matmul(d_inv, adj_tmp)
    
    return torch.tensor(norm_adj, dtype=torch.float32)

def Hybrid_Collaborative_Augmentation(A, Xn, Xm, t_l, t_m):
    # 处理稀疏张量
    if A.is_sparse:
        A_dense = A.to_dense()
    else:
        A_dense = A
    
    # 移除对角线元素
    A_tmp = A_dense - torch.diag_embed(torch.diag(A_dense))
    
    # 使用专门的稀疏矩阵归一化函数
    A_norm = normalize_adj_sparse(A_tmp, self_loop=True, symmetry=True)
    
    if args.n_input != -1 or args.dataset == 'amap':
        I = torch.eye(A.shape[0]).float()
        L = I - A_norm.float()
    else:
        I = torch.eye(A.shape[0])
        L = I - A_norm
    
    Xn = torch.tensor(Xn) if not isinstance(Xn, torch.Tensor) else Xn
    Xm = torch.tensor(Xm) if not isinstance(Xm, torch.Tensor) else Xm

    X_l = add_gaussian_noise(Xn, sigma=args.sigma)
    X_m = apply_random_mask(Xm, mask_ratio=args.mask_ratio)

    for i in range(t_l):
        X_l = (I - L) @ X_l
    for i in range(t_m):
        X_m = (I - L) @ X_m

    X = (X_l + X_m) / 2
    return X.float()

def comprehensive_similarity(Za, Zb, Ea, Eb, alpha):
    Za_Zb = torch.cat([torch.cat([Za @ Za.T, Za @ Zb.T], dim=1),
                       torch.cat([Zb @ Za.T, Zb @ Zb.T], dim=1)], dim=0)

    Ea_Eb = torch.cat([torch.cat([Ea @ Ea.T, Ea @ Eb.T], dim=1),
                       torch.cat([Eb @ Ea.T, Eb @ Eb.T], dim=1)], dim=0)

    S = alpha * Za_Zb + (1 - alpha) * Ea_Eb
    return S


def Sample_Adaptive_Differential_Awareness_infoNCE(S, W, pos_neg_weight, pos_weight, node_num):
    pos_neg = W * torch.exp(S * pos_neg_weight)
    pos = torch.cat([torch.diag(S, node_num), torch.diag(S, -node_num)], dim=0)
    pos = torch.exp(pos * pos_weight)
    neg = (torch.sum(pos_neg, dim=1) - pos)
    loss = (-torch.log(pos / (pos + neg))).sum() / (2 * node_num)
    return loss

def square_euclid_distance(Z, center):
    # 确保Z是tensor
    if not isinstance(Z, torch.Tensor):
        Z = torch.tensor(Z)
    
    # 确保center是tensor
    if not isinstance(center, torch.Tensor):
        center = torch.tensor(center)
    
    # 确保张量在同一设备上
    if hasattr(Z, 'is_cuda') and hasattr(center, 'is_cuda'):
        if Z.is_cuda != center.is_cuda:
            if Z.is_cuda:
                center = center.cuda()
            else:
                center = center.cpu()
    
    ZZ = (Z * Z).sum(-1).reshape(-1, 1).repeat(1, center.shape[0])
    CC = (center * center).sum(-1).reshape(1, -1).repeat(Z.shape[0], 1)
    ZZ_CC = ZZ + CC
    ZC = Z @ center.T
    distance = ZZ_CC - 2 * ZC
    return distance

def high_confidence(Z, center):
    # 确保Z是tensor
    if not isinstance(Z, torch.Tensor):
        Z = torch.tensor(Z)
    
    # 确保center是tensor
    if not isinstance(center, torch.Tensor):
        center = torch.tensor(center)
    
    # 确保张量在同一设备上
    if hasattr(Z, 'is_cuda') and hasattr(center, 'is_cuda'):
        if Z.is_cuda != center.is_cuda:
            if Z.is_cuda:
                center = center.cuda()
            else:
                center = center.cpu()
    
    distance_norm = torch.min(F.softmax(square_euclid_distance(Z, center), dim=1), dim=1).values
    value, _ = torch.topk(distance_norm, int(Z.shape[0] * (1 - args.tao_l)))
    index = torch.where(distance_norm <= value[-1],
                        torch.ones_like(distance_norm), torch.zeros_like(distance_norm))

    high_conf_index_v1 = torch.nonzero(index).reshape(-1, )
    high_conf_index_v2 = high_conf_index_v1 + Z.shape[0]
    H = torch.cat([high_conf_index_v1, high_conf_index_v2], dim=0)
    
    # 确保H在CPU上进行numpy操作
    H_cpu = H.cpu()
    H_mat = np.ix_(H_cpu.numpy(), H_cpu.numpy())
    return H, H_mat

def pseudo_matrix(P, S, node_num):
    # 确保P是tensor
    if not isinstance(P, torch.Tensor):
        P = torch.tensor(P)
    
    # 确保S是tensor
    if not isinstance(S, torch.Tensor):
        S = torch.tensor(S)
    
    # 确保P和S在同一设备上
    if hasattr(S, 'device') and hasattr(P, 'device'):
        if S.device != P.device:
            P = P.to(S.device)
    
    P = torch.cat([P, P], dim=0)
    Q = (P == P.unsqueeze(1)).float()
    
    # 确保Q和S在同一设备上
    if hasattr(S, 'device'):
        Q = Q.to(S.device)
    
    S_norm = (S - S.min()) / (S.max() - S.min())
    W_1 = torch.exp(torch.abs(Q - S_norm) ** args.beta * Q)
    W_0 = torch.exp(torch.abs(1 - S_norm) ** args.gama * (1 - Q))
    W_mat = W_1 + W_0
    W = torch.cat([torch.diag(W_mat, node_num), torch.diag(W_mat, -node_num)], dim=0)
    return W, W_mat

def analyze_cluster_assignments(pred_labels: torch.Tensor, true_labels: torch.Tensor, save_csv_path: str = None):
    """
    基于多数投票将每个预测簇对齐到一个真实标签，统计整体与每簇表现，返回错误样例详情。
    Args:
        pred_labels: 1D tensor，模型输出的聚类簇ID（如phi返回的P）
        true_labels: 1D tensor，真实标签y
        save_csv_path: 可选，保存节点级别对齐结果到CSV路径

    Returns:
        dict，包含总体准确率、正确/错误索引、簇到标签映射、每簇统计、对齐后的预测标签和错误详情
    """
    pred = pred_labels.detach().cpu().long().flatten()
    true = true_labels.detach().cpu().long().flatten()
    n = pred.numel()
    if n == 0:
        return {
            'total': 0, 'num_correct': 0, 'num_wrong': 0, 'acc': 0.0,
            'correct_indices': [], 'wrong_indices': [], 'mapping': {},
            'per_cluster': [], 'mapped_pred_labels': torch.empty(0, dtype=torch.long),
            'wrong_details': []
        }

    # 预测簇数（假设簇ID从0开始连续）
    num_pred_clusters = int(pred.max().item()) + 1
    mapped_pred = torch.empty_like(pred)
    mapping = {}
    per_cluster = []

    # 多数投票对齐：每个预测簇 -> 一个真实标签
    for c in range(num_pred_clusters):
        idx = (pred == c).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            mapping[c] = -1
            per_cluster.append({'cluster': c, 'mapped_to': -1, 'size': 0, 'correct': 0, 'wrong': 0})
            continue
        true_c = true[idx]
        vals, counts = torch.unique(true_c, return_counts=True)
        top = int(counts.argmax().item())
        mapped_to = int(vals[top].item())
        mapping[c] = mapped_to
        mapped_pred[idx] = mapped_to

        correct_c = int((true_c == mapped_to).sum().item())
        size_c = int(idx.numel())
        per_cluster.append({
            'cluster': c, 'mapped_to': mapped_to, 'size': size_c,
            'correct': correct_c, 'wrong': size_c - correct_c
        })

    # 总体正确/错误
    correct_mask = (mapped_pred == true)
    correct_indices = torch.where(correct_mask)[0].cpu().tolist()
    wrong_indices = torch.where(~correct_mask)[0].cpu().tolist()
    acc = float(correct_mask.float().mean().item())

    # 错误详情
    wrong_details = []
    for i in wrong_indices:
        wrong_details.append({
            'node_id': int(i),
            'pred_cluster': int(pred[i].item()),
            'mapped_label': int(mapped_pred[i].item()),
            'true_label': int(true[i].item())
        })

    # 可选：保存每个节点的对齐后标签到CSV
    if save_csv_path:
        with open(save_csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "pred_cluster", "mapped_label", "true_label", "is_correct"])
            for i in range(n):
                w.writerow([
                    i,
                    int(pred[i].item()),
                    int(mapped_pred[i].item()),
                    int(true[i].item()),
                    bool(mapped_pred[i].item() == true[i].item())
                ])
        print(f"已保存对齐后的节点级结果: {save_csv_path}")

    return {
        'total': n,
        'num_correct': len(correct_indices),
        'num_wrong': len(wrong_indices),
        'acc': acc,
        'correct_indices': correct_indices,
        'wrong_indices': wrong_indices,
        'mapping': mapping,
        'per_cluster': per_cluster,
        'mapped_pred_labels': mapped_pred,  # cpu tensor
        'wrong_details': wrong_details
    }





