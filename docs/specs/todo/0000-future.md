1. 增加数据集 (done)

2. 防止train/operator_dino_loss坍缩 （改变centering temp？；增加f）
或许是因为f的数量太少了所以一定会坍缩，增加f的数量可能会有帮助

3. 改一下curriculum的配置(加入新数据的step，增加新数据的权重); 加入新数据时先稍微降低teacher EMA 的lambda让 Teacher 能够更快地吸收难数据带来的新特征梯度，随后再慢慢余弦退火

4. 加上lr cosine warmup schedule；适当增大lr 到正比于 sqrt(bs)

5. Find inspiration from swav

6. projection head? （代码已改，还没跑实验）

7. 混合精度

8. sequence packing解决训练过慢的问题

9999. 参考dino.txt 拼接cls token和patch tokens (deprecate)
这是一个非常敏锐且极具启发性的问题。思考将下游的成功经验反推回上游的预训练（Pre-training）阶段，正是做学术研究（尤其是探索基础模型架构时）非常好的直觉。直接回答你的问题：在代码实现上完全可以，但在自监督学习（SSL）的优化逻辑和物理意义上，这样做不仅可能收益甚微，甚至会破坏 DINO 系列模型最引以为傲的密集特征（Dense Features）质量。要理解这背后的深层原因，我们需要剖析多模态对齐（dino.txt）与纯视觉自监督（DINOv2）在**优化目标（Objective）和信息流动（Information Flow）**上的本质差异 。1. 为什么 dino.txt 需要 Concatenation Pooling？（跨模态的维度瓶颈）在 dino.txt 中，模型需要将一幅图像（包含全局概念和大量局部细节）对齐到一段自然语言文本上。文本编码器输出的是一个单一的 $1D$ 向量（文本的全局语义）。
因为目标空间（文本）被压缩到了单一向量，为了让梯度能够同时回传给视觉的 [CLS] token 和所有的 Patch token，作者不得不把局部 Patch 平均池化后与 [CLS] 拼接 。这是一种“不得已而为之”的降维妥协，目的是在没有像素级文本标注的情况下，强迫局部 Patch 也参与到图文对比学习的梯度更新中 。+12. 为什么 DINO 本身预训练不需要，也不应该使用它？DINO/DINOv2 采用的是基于自蒸馏（Self-Distillation）的纯视觉无监督学习。它的目标是让 Student 网络和 Teacher 网络在不同视角的图像裁剪（Crops）上输出一致的特征。如果你在 DINO 的预训练中采用 $g = [c; \sigma([f_1, \dots, f_N])]$ 并让 Student 和 Teacher 匹配这个拼接向量，会导致以下几个严重的数学与表征问题：抹杀空间位置敏感性（Spatial Smoothing）： DINOv2 之所以在分割等下游任务上表现极佳，是因为它引入了类似 iBOT 的掩码图像建模（Masked Image Modeling）目标。它强迫 Student 的每一个特定位置的 Patch 去精准预测 Teacher 在相同位置的 Patch。如果你在损失函数之前将所有 Patch 进行了平均池化（Average Pooling），相当于把整张图的局部特征揉成了一团。这会丢失空间位置信息，导致模型学出的 Patch 特征趋于同质化（过度平滑），破坏边缘感知能力。优化目标的冗余与退化（Trivial Solutions）： 在 SSL 中，如果没有强有力的负样本或结构约束，Student 和 Teacher 很容易陷入表征坍塌（Representation Collapse）。如果强制匹配拼接向量，网络可能会发现一条“捷径”：让 [CLS] 承担所有的语义对齐工作，而让所有的 $f_i$ 输出常数或极其相似的向量，这样平均池化后的结果依然容易匹配，但局部特征实际上已经坍塌。DINOv2 的解耦设计更优： DINOv2 实际上在预训练时已经同时处理了全局和局部特征，但它是**解耦（Decoupled）**计算损失的。它使用交叉熵损失独立优化全局的 [CLS] token，同时使用局部损失（Local Loss）独立优化各个 Patch token 。这种解耦保证了全局语义的聚合不会干扰局部细节的独立演化。