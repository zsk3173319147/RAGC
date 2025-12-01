import os
import warnings
os.environ['OMP_NUM_THREADS'] = '6'
warnings.filterwarnings("ignore", category=UserWarning)
from tqdm import tqdm
import numpy as np
import torch
from torch import optim
import argparse

# --- 可视化相关导入 ---
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
# --- 结束导入 ---

# 确保可以找到 RAGC 的模块
from utils import *
from setup import setup_args
from model import sample_aware_network

def fix_seed(seed):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- [核心修改 1]: 设置全局字体 ---
try:
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'Palatino', 'serif']
    print("Font set to Times New Roman for publication quality.")
except Exception as e:
    print(f"Could not set font to Times New Roman, using default. Error: {e}")
# --- [修改结束] ---


# --- [核心修改 2]: 复制我们最终版的绘图函数 ---
def plot_tsne_final_style(
    embeddings, 
    labels, 
    dataset_title: str,
    model_name: str,
    save_path: str,
    perplexity: int = 50,
    point_size: int = 40,
    random_state: int = 42
):
    """生成与目标示例风格完全一致的 t-SNE 可视化图"""
    if isinstance(embeddings, torch.Tensor): embeddings = embeddings.detach().cpu().numpy()
    if isinstance(labels, torch.Tensor): labels = labels.detach().cpu().numpy()

    print(f"Running t-SNE for '{model_name} on {dataset_title}' with perplexity={perplexity}...")
    
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state, max_iter=1000, learning_rate='auto', init='pca')
    embeddings_2d = tsne.fit_transform(embeddings)
    score = silhouette_score(embeddings_2d, labels)
    
    fig, ax = plt.subplots(figsize=(9, 8), facecolor='white')
    ax.set_facecolor('white')
    
    num_classes = len(np.unique(labels))
    palette = sns.color_palette("tab10", n_colors=num_classes)
    
    sns.scatterplot(
        ax=ax, x=embeddings_2d[:, 0], y=embeddings_2d[:, 1], hue=labels,
        palette=palette, s=point_size, linewidth=0, legend=False
    )
    
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('')
    ax.set_ylabel(model_name, fontsize=24, rotation=90, labelpad=30)
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    formatted_title = dataset_title.replace('_', '-').capitalize()
    ax.set_title(formatted_title, fontsize=26, weight='normal', pad=50)
    
    ax.text(0.95, 0.05, f'Silhouette score: {score:.3f}',
            verticalalignment='bottom', horizontalalignment='right',
            transform=ax.transAxes, fontsize=16,
            bbox={'facecolor': 'wheat', 'alpha': 0.7, 'pad': 5, 'edgecolor': '#a89d82', 'boxstyle': 'round,pad=0.4'})
            
    title_pos_y = ax.title.get_position()[1]
    fig.add_artist(plt.Line2D([0.1, 0.9], [title_pos_y - 0.045, title_pos_y - 0.045], 
                              color='black', lw=1.5, transform=fig.transFigure, solid_capstyle='butt'))
    fig.add_artist(plt.Line2D([0.1, 0.9], [title_pos_y - 0.055, title_pos_y - 0.055], 
                              color='black', lw=0.8, transform=fig.transFigure, solid_capstyle='butt'))
             
    if save_path:
        print(f"Saving plot to {save_path}")
        fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()


# --- [核心修改 3]: 重构主程序入口 ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RAGC Visualization Script.')
    # 您需要根据 RAGC 的数据集命名来指定，例如 'cora' 或您自己的超图数据集名称
    parser.add_argument('--dataset', type=str, required=True, help='Dataset to visualize (e.g., cora)')
    parser.add_argument('--model_name', type=str, default='RAGC', help='Name to display on the plot')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for training and t-SNE')
    args = parser.parse_args()

    # 1. 加载配置和数据
    # 判断是否为超图数据集 (根据 RAGC 的逻辑)
    is_hypergraph = args.dataset in ["hypergraph"] # 请根据 RAGC 的要求修改这里的列表
    
    # setup hyper-parameter
    ragc_args = setup_args(args.dataset)
    ragc_args.seed = args.seed # 使用命令行传入的种子
    
    print(f"\n--- Loading data for {ragc_args.dataset} ---")
    fix_seed(ragc_args.seed)

    if is_hypergraph:
        X, y, A, node_num, cluster_num = load_graph_data(
            ragc_args.dataset, show_details=True, is_hypergraph=True)
    else:
        X, y, A, node_num, cluster_num = load_graph_data(
            ragc_args.dataset, show_details=True)

    # 2. 初始化模型
    RAGC = sample_aware_network(
        input_dim=X.shape[1], hidden_dim=ragc_args.dims, act=ragc_args.activate, n_num=node_num)
    
    optimizer = optim.Adam(RAGC.parameters(), lr=ragc_args.lr)
    
    # 准备辅助张量
    mask = torch.ones([node_num * 2, node_num * 2]) - torch.eye(node_num * 2)
    A, RAGC, mask = map(lambda x: x.to(ragc_args.device), (A, RAGC, mask))

    # 3. 运行完整的训练流程
    print(f"\n--- Training {args.model_name} on {args.dataset} for 400 epochs ---")
    ragc_args.tao_l = ragc_args.tao
    
    for epoch in tqdm(range(400), desc=f"Training {args.model_name}..."):
        # 训练模式
        RAGC.train()
        
        # 增强
        X_aug = Hybrid_Collaborative_Augmentation(A, X, X, ragc_args.t_l, ragc_args.t_m).to(ragc_args.device)

        # 编码
        Za, Zb, Ea, Eb = RAGC(X_aug, A)

        # 计算损失
        S = comprehensive_similarity(Za, Zb, Ea, Eb, RAGC.alpha)
        loss = Sample_Adaptive_Differential_Awareness_infoNCE(S, mask, RAGC.pos_neg_weight, RAGC.pos_weight, node_num)

        # 优化
        loss.backward()
        optimizer.step()

        # 更新 A_aug
        with torch.no_grad():
            A_aug = (Za @ Zb.T + Ea @ Eb.T)
            A_aug = (A_aug - A_aug.min()) / (A_aug.max() - A_aug.min())
            A = A_aug * A

        # 伪标签和权重更新
        if epoch % 5 == 0:
            RAGC.eval()
            Za, Zb, Ea, Eb = RAGC(X_aug, A)
            S = comprehensive_similarity(Za, Zb, Ea, Eb, RAGC.alpha)
            Z = (Za + Zb) / 2
            acc, nmi, ari, f1, P, center = phi(Z, y, cluster_num) # phi 内部有 kmeans
            H, H_mat = high_confidence(Z, center)
            M, M_mat = pseudo_matrix(P, S, node_num)
            RAGC.pos_weight[H] = M[H].data
            RAGC.pos_neg_weight[H_mat] = M_mat[H_mat].data
            ragc_args.tao_l = max(ragc_args.tao * 0.1, ragc_args.tao_l * 0.95)

    # 4. 获取最终的节点嵌入
    print("\n--- Generating final embeddings ---")
    RAGC.eval()
    with torch.no_grad():
        # 需要再次进行数据增强，以获得最终的 Z
        X_aug = Hybrid_Collaborative_Augmentation(A, X, X, ragc_args.t_l, ragc_args.t_m).to(ragc_args.device)
        Za, Zb, Ea, Eb = RAGC(X_aug, A)
        final_embeddings = (Za + Zb) / 2

    # 5. 调用绘图函数
    print("\n--- Generating t-SNE plot ---")
    plot_tsne_final_style(
        embeddings=final_embeddings,
        labels=y, # RAGC 的 load_graph_data 返回的真实标签是 y
        dataset_title=args.dataset,
        model_name=args.model_name,
        save_path=f"tsne_{args.model_name}_{args.dataset}.pdf",
        random_state=args.seed
    )

    print("\nVisualization complete!")