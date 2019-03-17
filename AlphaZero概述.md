## 蒙特卡洛树搜索

首先我们考虑用搜索树解决棋类问题，假设有10x10的棋盘，那么第一层有100个子节点，第二层有99个子节点...，遍历整个状态空间，搜索复杂度为100!，也就是说我们要时间复杂度O(n!)才能知道哪些节点赢率大。

![](imgs/mcts.png)

为了简化计算量，诞生了蒙特卡洛树搜索这种启发式搜索算法，比如用计算机模拟游戏1500次然后输出胜率最高的下棋位置。

模拟的步骤如下：

每一次搜索类似于一次递归

1. Select，如果当前节点不是叶子节点则通过特定的UCT算法（探索-利用算法，通过胜率值（q值）以及先验概率得到，胜率/先验概率越高选择几率越大）找出最优的下一个落子位置，搜索进入下一层，直到当前节点是叶子节点。
   
2. Expand and evaluate，如果当前节点是叶子节点，这里分为两种情况：
   * 当前节点游戏结束，某一方获胜，则进行Backup向上回溯更新父节点的胜率值
   * 如果游戏没有结束，则用神经网络预测当前节点的胜率和下一层的先验概率，用这个先验概率展开此节点，然后进行Backup向上回溯更新父节点的胜率值（q值）
  
3. Backup，每个节点保存一个胜率值（q值），q值等于赢的次数/访问次数，backup从结束状态向上更新这个值以及访问次数。

4. Play，实际游戏中落子的时候选择根节点下访问次数最多的子节点即可（因为q值越大的节点select的概率越大，访问次数也越多）。

## 神经网络
AlphaZero的输入状态是一个 1 x C x N x N 的张量，其中N表示棋盘大小，C表示特征图个数
在五子棋的实践中，C=3, 第一个特征图 1 x N x N 表示当前玩家落子，第二个特征图表示对手落子，第三个特征图表示对手最近一次落子位置。

神经网络架构
AlphaZero使用了十几层的深度残差网络作为主体结构，最后用两个1x1的卷积导出两个预测头：
1. Policy Head: 输出当前最优的落子概率，即蒙特卡洛树搜索中的先验概率（由softmax输出）
2. Value Head: 输出当前局面，当前玩家的胜率

## 深度强化学习 & 自对弈训练

简单的说深度强化学习就是利用环境生成训练数据，然后通过类似监督学习的方式训练神经网络。

![](imgs/self_play.png)


比如在AlphaZero中通过蒙特卡洛树搜索自己和自己下棋，生成对应的棋谱（包括当前的局面，最后谁赢了，蒙特卡洛树搜索得到的概率，还有一些附加信息），然后利用这些棋谱训练神经网络。

接下来，用新的训练好的神经网络继续进行蒙特卡洛树搜索自对弈，生成新的棋谱用于下一次训练，这样神经网络会逐渐收敛。


## 并行版蒙特卡洛树搜索

**Tree Parallelization**

上文蒙特卡洛树搜索是一个线性的过程，实际上我们可以同时并行进行N次模拟，所以对一些关键数据就要加锁，比如蒙特卡洛树的父子节点关系，访问次数，q值等。

也有人研发出了一些无锁的算法[5]，但是因为预先分配树节点的关系，对内存的占用量极大，一般的机器跑不起来，所以这里用的是加锁版的并行蒙特卡洛树搜索。

**Root Parallelization**

同时运行多个MCTS生成训练数据即基于Root的并行，所以Tree并行+Root并行可使训练速度提升数十倍。

**Virtual Loss[4]**

如果我们简单的把蒙特卡洛搜索并行化，那么会遇到一个问题：N个线程经常会搜索同一个节点，这样我们的并行化就失去了意义，因为搜索同一个节点意味着重复工作。所以在UCT算法中，当一个节点被一个线程访问时，我们加入一个Virtual Loss的惩罚，这样其它线程就不太可能会选择这个节点进行搜索。

**线程池**

用C++11实现一个线程池，把每一次蒙特卡洛树搜索的模拟过程当作一个task，扔进线程池执行实现并行。

**LibTorch**

LibTorch是PyTorch的C++ API，因为我们的蒙特卡洛树搜索是用C++实现的，所以当蒙特卡洛树搜索用到神经网络时候（即Expand这步），用C++的API可以绕开Python GIL全局锁。

## 重要事项
**CUDA Stream**

CUDA Stream支持多个线程并发调用CUDA, 但由于LibTorch的问题没有使用多个stream，这也导致了多线程争用default stream，限制了GPU的利用率

目前使用的解决方法是：用一个队列合并多个预测为一个batch，然后走default stream一次性预测，经测试使得搜索效率提升了数倍

## Python扩展封装
为了方便开发，我们可以把C++实现的代码封装为Python扩展，这里使用的是SWIG这个库，只需要写一个library.i文件就能快速封装C++源码，缺点是对C++11支持一般。也可以用PyBind11来代替。

SWIG指令文件见 src/library.i

## 更多
数学细节可以看一看AlphaZero的原文[1][2]以及MCTS Parallelization[3]的论文，再结合代码就很容易理解了。

关于并行MCTS还可参考GPU版的蒙特卡洛树搜索[6]

## 参考论文

1. Mastering the Game of Go without Human Knowledge
2. Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm
3. Parallel Monte-Carlo Tree Search
4. An Analysis of Virtual Loss in Parallel MCTS
5. A Lock-free Multithreaded Monte-Carlo Tree Search Algorithm
6. Parallel Monte Carlo Tree Search on GPU



