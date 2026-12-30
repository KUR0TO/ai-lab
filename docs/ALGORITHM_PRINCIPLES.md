# AI-SEC 基础实验算法原理与参考文献

本文档总结本仓库完成的 **AI-SEC 基础题 B01–B17** 所涉及的核心深度学习、强化学习、图神经网络与自然语言处理算法原理，并列出相关经典论文参考文献。

## 1. 感知机与激活函数（B01、B02）

- **前馈神经网络（MLP）**：由若干线性变换与非线性激活函数复合而成：
  $$h^{(l)} = \sigma(W^{(l)} h^{(l-1)} + b^{(l)})$$
  采用交叉熵损失结合反向传播（Backpropagation）与随机梯度下降/Adam 优化网络参数。
- **典型激活函数及导数**：
  - Sigmoid：$\sigma(x)=\frac{1}{1+e^{-x}}$，$\sigma'(x)=\sigma(x)(1-\sigma(x))$；在 $|x|$ 较大时易出现梯度饱和。
  - Tanh：$\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}$，$\tanh'(x)=1-\tanh^2(x)$，零均值输出。
  - ReLU：$\max(0,x)$，正半轴导数恒为 1，有效缓解梯度消失。
  - LeakyReLU：$\max(\alpha x, x)$（$\alpha=0.01$），保留负半轴微小梯度以避免“神经元死亡”。

## 2. 卷积神经网络与数据增强（B03、B14、B15、B16）

- **LeNet-5**：采用 $5\times 5$ 卷积与 $2\times 2$ 池化交替提取空间局部特征，最后由全连接层输出分类 logits。
- **AlexNet / VGG 设计思想**：AlexNet 引入 Dropout 正则化与较深特征提取结构；VGG 通过连续堆叠 $3\times 3$ 小卷积核，在相同感受野下减少参数并增加非线性表达能力。
- **在线数据增强**：通过在每个训练 epoch 对输入图像施加随机仿射变换（旋转、平移、缩放），在不改变标签语义的前提下扩充训练样本分布，显著提升模型在未知测试集上的泛化能力。
- **优化策略**：采用 `AdamW` 解耦权重衰减、余弦退火学习率（Cosine Annealing）、标签平滑（Label Smoothing）以及指数移动平均（EMA）权重来降低方差并提升测试精度。

## 3. 预训练目标检测推理（B04）

- **Faster R-CNN（两阶段目标检测）**：先通过主干网络与区域候选网络（RPN）生成候选框（Proposals），再经 RoI Align 提取固定尺度特征并完成边界框回归与类别预测。推理阶段按置信度阈值过滤低分检测框，并与非极大值抑制（NMS）配合输出最终目标集合。

## 4. 循环神经网络与文本建模（B05、B06）

- **基础 RNN 与正交初始化**：隐藏状态更新为 $h_t = \tanh(W_{ih} x_t + W_{hh} h_{t-1} + b)$。对循环权重 $W_{hh}$ 使用正交初始化（Orthogonal Initialization）可使雅可比矩阵奇异值接近 1，有效缓解长序列模式检测（如子序列 `[7, 5]` 识别）中的梯度消失或爆炸问题。
- **LSTM 字符级语言模型**：通过输入门 $i_t$、遗忘门 $f_t$、输出门 $o_t$ 与细胞状态 $c_t$ 实现长期信息记忆：
  $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t,\quad h_t = o_t \odot \tanh(c_t)$$
  自回归采样阶段引入温度系数 $T$ 对 logits 缩放，以控制生成多样性与保守程度。

## 5. 生成对抗网络与训练稳定性（B07、B08）

- **GAN 最小最大博弈**：
  $$\min_G \max_D V(D,G) = \mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))]$$
- **DCGAN**：生成器采用转置卷积与 BatchNorm + ReLU 逐步上采样，末端使用 Tanh；判别器采用步长卷积与 LeakyReLU(0.2) 逐步下采样，末端使用 Sigmoid。
- **稳定化策略对比**：
  - **Label Smoothing**：将真实样本目标从硬标签 `1.0` 平滑为 `0.9`，避免判别器过度自信导致梯度消失。
  - **Gradient Penalty（WGAN-GP 风格）**：在真实与生成样本的随机线性插值点 $\hat{x}=\alpha x+(1-\alpha)\tilde{x}$ 上惩罚 $(\|\nabla_{\hat{x}}D(\hat{x})\|_2-1)^2$，近似施加 1-Lipschitz 约束。
- **独立验证与优化**：本仓库在本地通过多随机种子参考 GAN 集合（留出独立种子作验证集）构造解耦评估基准，结合双时间尺度更新规则（TTUR）、EMA 以及轻度 R1 正则化提升生成器质量与判别器对未知伪造样本的泛化检测能力。

## 6. 强化学习（B09、B10）

- **Q-Learning**：基于贝尔曼最优方程更新动作价值表：
  $$Q(s,a) \leftarrow Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]$$
  在迷宫环境中结合 $\epsilon$-贪心探索收敛到与广度优先搜索（BFS）等长的最短路径。
- **DQN / Double DQN（CartPole）**：使用神经网络逼近 $Q(s,a;\theta)$，结合经验回放缓冲区（Experience Replay）打破样本相关性，以及目标网络（Target Network）稳定 TD 目标。Double DQN 将动作选择与价值评估解耦，缓解 Q 值过估计。

## 7. 图卷积网络（B11）

- **GCN 节点分类**：设带自环的归一化邻接矩阵为 $\hat{A} = \tilde{D}^{-1/2}(A+I)\tilde{D}^{-1/2}$，双层图卷积网络的前向传播为：
  $$Z = \hat{A}\,\text{ReLU}(\hat{A} X W^{(0)} + b^{(0)})\,W^{(1)} + b^{(1)}$$
  训练仅在含标签掩码（`label_mask`）的训练节点上计算交叉熵损失，本仓库进一步在训练节点内部通过 5 折交叉验证调优 Dropout、权重衰减、DropEdge 与随机权重平均（SWA）。

## 8. 注意力机制、Transformer 与预训练 BERT 微调（B12、B13、B17）

- **缩放点积多头自注意力**：
  $$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
  通过并行多头投影捕捉不同子空间的语义依赖。
- **Transformer 编码器**：结合正弦位置编码、多头自注意力、残差连接、层归一化与前馈网络完成文本序列建模。
- **BERT 预训练微调**：基于双向 Transformer 编码器在 AG News 语料上端到端微调分类头，配合线性预热、余弦学习率衰减及权重衰减实现高泛化文本分类。

## 参考文献

1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
2. Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *NeurIPS*.
3. Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*.
4. Ren, S., He, K., Girshick, R., & Sun, J. (2015). Faster R-CNN: Towards real-time object detection with region proposal networks. *NeurIPS*.
5. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
6. Goodfellow, I., Pouget-Abadie, J., Mirza, M., et al. (2014). Generative adversarial nets. *NeurIPS*.
7. Radford, A., Metz, L., & Chintala, S. (2016). Unsupervised representation learning with deep convolutional generative adversarial networks. *ICLR*.
8. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved training of Wasserstein GANs. *NeurIPS*.
9. Heusel, M., Ramsauer, H., Unterthiner, T., Nessler, B., & Hochreiter, S. (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *NeurIPS*.
10. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
11. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
12. Kipf, T. N., & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *ICLR*.
13. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). Attention is all you need. *NeurIPS*.
14. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT*.
