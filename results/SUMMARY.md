# 平台成绩汇总（`myScore` 最高分）

由 `tools/write_summary.py` 从平台 `/api/questions?category=basic&view=hall` 读取，
并配对 `results/<Bxx>/` 中产生该分数的提交记录。

| 题号 | 题目 | 最高分 | 主要指标 |
|---|---|---:|---|
| B01 | 前馈神经网络实现 | 100.00 | test_accuracy=100, n_test=30 |
| B02 | 激活函数对比可视化 | 100.00 | checks_passed=8, checks_total=8, per_activation.Sigmoid.max_err_f=0, per_activation.Sigmoid.max_err_g=0, per_activation.Sigmoid.pass_f=1, per_activation.Sigmoid.pass_g=1, per_activation.Tanh.max_err_f=0, per_activation.Tanh.max_err_g=0, per_activation.Tanh.pass_f=1, per_activation.Tanh.pass_g=1, per_activation.ReLU.max_err_f=0, per_activation.ReLU.max_err_g=0, per_activation.ReLU.pass_f=1, per_activation.ReLU.pass_g=1, per_activation.LeakyReLU.max_err_f=0, per_activation.LeakyReLU.max_err_g=0, per_activation.LeakyReLU.pass_f=1, per_activation.LeakyReLU.pass_g=1, tolerance=0.0001 |
| B03 | LeNet手写数字识别 | 98.60 | test_accuracy=95.05, n_test=2000, normalize.0=0.1307, normalize.1=0.3081 |
| B04 | 预训练目标检测模型推理 | 100.00 | n_images=10, run_inference_agreement=1, filter_predictions_agreement=1, reference_detections=118, threshold=0.5 |
| B05 | 基础RNN实现 | 94.55 | test_accuracy=94.4, n_test=2000 |
| B06 | LSTM文本生成 | 54.47 | next_token_accuracy=54.4749, cross_entropy=1.52389, perplexity=4.5901, vocab_size=62, n_tokens=29900 |
| B07 | DCGAN图像生成 | 55.61 | teacher_D_confidence_on_student_samples=0.5672, student_D_balanced_accuracy=0.6172, diversity_proxy=0.3786 |
| B08 | GAN训练稳定性对比 | 55.14 | per_method.Vanilla.teacher_D_confidence=0.5521, per_method.Vanilla.student_D_balanced_accuracy=0.7148, per_method.Vanilla.diversity_proxy=0.3788, per_method.Vanilla.quality=0.5663, per_method.Label_Smoothing.teacher_D_confidence=0.5419, per_method.Label_Smoothing.student_D_balanced_accuracy=0.6719, per_method.Label_Smoothing.diversity_proxy=0.3816, per_method.Label_Smoothing.quality=0.5488, per_method.Gradient_Penalty.teacher_D_confidence=0.531, per_method.Gradient_Penalty.student_D_balanced_accuracy=0.6562, per_method.Gradient_Penalty.diversity_proxy=0.3841, per_method.Gradient_Penalty.quality=0.5392, mean_quality=0.5514, gradient_penalty_ok=1, gradient_penalty_value=0.667285 |
| B09 | Q-Learning走迷宫 | 100.00 | success=1, steps=22, bfs_shortest=22, shortest_ratio=1 |
| B10 | DQN CartPole | 100.00 | mean_reward=500, episodes=20, max_reward=500 |
| B11 | GCN节点分类 | 87.11 | test_accuracy=86.5562, num_nodes=2708, num_features=1433, test_nodes=543, split_seed=42 |
| B12 | Transformer编码器 | 90.82 | test_accuracy=90.8158, vocab_size=42254 |
| B13 | 多头注意力可视化 | 100.00 | checks.output_shape=1, checks.output_match=1, checks.attention_shape=1, checks.attention_match=1, checks.row_sum=1, checks_passed=5, checks_total=5, output_shape.0=1, output_shape.1=10, output_shape.2=128, attention_shape.0=1, attention_shape.1=4, attention_shape.2=10, attention_shape.3=10 |
| B14 | PyTorch训练流程与TensorBoard | 99.04 | test_accuracy=99.04, n_test=10000 |
| B15 | 数据增强对比 | 98.30 | baseline_accuracy=95.05, augmented_accuracy=96.2, difference=1.15, augment_transform_contract.present=1, augment_transform_contract.callable=1, augment_transform_contract.output_shape.0=1, augment_transform_contract.output_shape.1=28, augment_transform_contract.output_shape.2=28, augment_transform_contract.ok=1, normalize.0=0.1307, normalize.1=0.3081 |
| B16 | 经典CNN图像分类架构对比 | 98.98 | per_model_accuracy.LeNet=95.5, per_model_accuracy.AlexNetMini=97.1, per_model_accuracy.VGGNetMini=96.95, mean_accuracy=96.5167, normalize.0=0.1307, normalize.1=0.3081 |
| B17 | 预训练BERT微调 | 94.34 | test_accuracy=94.3359, evaluated_samples=1024, full_test_samples=7600, sampling_seed=42, n_test=1024 |

**合计：17 题，总分 1526.96 / 1700**
