# GroupSpliceNet：协议 A 的修正版

主模型保留六个独立组编码器、每类每组一个原型、最近原型距离分类，以及
已知验证集上按真实类别拟合的中位数和 IQR 标准化组距离。唯一主拒识分数是
预测类的各组标准化距离超过中位数部分之和；仅当分数严格大于已知验证集的
95% 分位数时拒识。拼接流只用于拼接损失；默认替换约 25%，损失系数 0.1。

拼接损失使用与分类相同的归一化原型，原型在该损失中断开梯度；`--splice-margin`
控制拼接间隔。条件预测器默认不训练。启用 `--train-conditional-probe` 只为
最大组残差对照拟合预测器，不改变主分数；如果未启用，则最大组残差来自未训练
的预测器，不能当作训练好的残差方法。四个分数均由同一冻结包报告。

## 严格数据流程

- 只支持 CSE-CIC-IDS2018 协议 A、71 维完整特征和来源文件加 30 秒时间箱。
- 先只扫描已知类别的标签和时间戳，按 `(来源文件名, 30 秒时间箱)` 统计已知类
  数量，再基于 seed 做分组分层，保证训练、验证、测试具有已知类的最低样本覆盖。
  这一步不解析流量特征，也不使用未知类别的时间戳或统计。70/15/15 是目标比例，
  整个时间箱不拆分，因此不保证样本数精确按比例划分。
- 第一阶段只解析、去重和预处理**已知 train/validation** 的特征；只在已知 train
  拟合预处理，只在已知 validation 选模型、拟合组尺度和冻结阈值。
- 源 CSV 中不同划分的行交错，第一阶段必须扫描原始 CSV 文本，才能读取标签和
  时间戳并过滤；被过滤的原始文本会短暂经过 CSV 解析器，但其特征不会被转换、
  去重、拟合或输入模型。不能把这一过程描述为完全没有扫描过测试行的原始字节。
- 冻结包写入后才解析固定测试时间箱中的已知与未知特征。未知类落在 train 或
  validation 时间箱的行会被排除，不会移入测试时间箱；没有任何已知类记录的
  时间箱默认归入测试。最终未知样本总数可能少于旧实验。测试类缺失会显式报错，
  不会自动换 seed 直到出现有利结果。
- 时间箱之间严格隔离，但不保证不同时间箱内的流属于不同网络会话。

冻结包记录划分版本、已知类时间箱分配计划、种子、类别、特征顺序、数据文件名/
大小/修改时间及预处理参数。单独复评时复用这些参数和计划，并核对数据；缺少严格划分记录的旧
冻结包不能静默套用新协议。旧权重和旧指标仍可保留，但新旧结果不能直接当成
同一划分下的对比。原有独立基线的数据加载器尚未迁移到这套新划分，正式比较前
必须先对齐，不能直接把旧基线数值放入新协议的对比表。

## 使用

训练会在冻结包写好后继续读取测试集并生成报告。必须指定新输出目录；已有
`model_best.pt` 或 `freeze_bundle.pt` 的目录会拒绝覆盖。

```bash
python train_group_splice.py --dataset CICIDS2018 --protocol A \
  --data-dir /root/autodl-tmp/PGE-ProtoNet/data/raw \
  --output-dir /root/autodl-tmp/PGE-ProtoNet/outputs/group_splice_fixed \
  --split-strategy group --group-key time --group-time-bin-seconds 30 \
  --seeds 42 --epochs 30 --device cuda
```

模型选择只看已知验证 Macro-F1。训练完成后可用同一数据和相同 seed 从新冻结包
复评；实际路径取决于输出目录和 seed：

```bash
python train_group_splice.py --dataset CICIDS2018 --protocol A \
  --data-dir /root/autodl-tmp/PGE-ProtoNet/data/raw \
  --output-dir /root/autodl-tmp/PGE-ProtoNet/outputs/group_splice_fixed_eval \
  --eval-freeze-bundle /path/to/freeze_bundle.pt --seeds 42 --device cuda
```

调试测试只使用合成数据，不产生可用于论文的实验结果：

```bash
python -m pytest tests/test_group_splice.py tests/test_group_splice_protocol_a.py tests/test_dataset.py -q
```
