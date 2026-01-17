# 情感分析案例（AutoModelForSequenceClassification）

基于 Hugging Face AutoModelForSequenceClassification 的中文电商评论情感分析项目。该项目使用 Transformers 库提供的高级 API，实现了更简洁、更高效的情感分类模型。

## 项目简介

本项目使用 Hugging Face Transformers 库的 `AutoModelForSequenceClassification` 类，基于预训练的中文 BERT 模型进行微调，实现中文电商评论的情感分类。相比项目 11（base-bert），本项目使用了更高级的 API，代码更简洁，且自动包含分类头。

## 技术栈

- **深度学习框架**: PyTorch
- **预训练模型**: Hugging Face Transformers
- **数据处理**: Hugging Face Datasets, Pandas
- **可视化**: TensorBoard
- **进度显示**: tqdm

## 项目结构

```
12、情感分析案例（AutoModel4ClsClassfication）/
├── data/                          # 数据目录
│   ├── raw/                       # 原始数据
│   │   └── online_shopping_10_cats.csv
│   └── processed/                 # 处理后的数据
│       ├── train/                 # 训练集（Datasets 格式）
│       └── test/                  # 测试集（Datasets 格式）
├── logs/                          # TensorBoard 日志
├── models/                        # 微调后的完整模型
│   ├── config.json                # 模型配置
│   ├── pytorch_model.bin          # 模型权重
│   ├── tokenizer_config.json      # 分词器配置
│   └── vocab.txt                  # 词表
├── pretrained_models/             # 预训练模型目录
│   ├── config.json                # BERT 配置文件
│   ├── pytorch_model.bin          # 预训练权重
│   ├── tokenizer_config.json      # 分词器配置
│   └── vocab.txt                  # BERT 词表
└── src/                           # 源代码
    ├── config.py                  # 配置文件
    ├── dataset.py                 # 数据集加载
    ├── process.py                 # 数据预处理
    ├── train.py                   # 模型训练
    ├── evaluate.py                # 模型评估
    └── predict.py                 # 预测推理
```

## 模型架构

- **AutoModelForSequenceClassification**: 自动加载带分类头的 BERT 模型
- **分类头**: 自动添加的线性层，输出 2 个类别的 logits
- **输出**: 二分类情感标签（正面/负面）

### 与项目 11 的区别

| 特性 | 项目 11（base-bert） | 项目 12（本项目） |
|------|---------------------|------------------|
| 模型加载 | `AutoModel.from_pretrained()` | `AutoModelForSequenceClassification.from_pretrained()` |
| 分类头 | 手动添加 `nn.Linear` | 自动包含分类头 |
| 损失函数 | 手动定义 `BCEWithLogitsLoss` | 模型内置，自动计算 |
| 输出处理 | 手动提取 [CLS] token | 自动处理，直接输出 logits |
| 代码复杂度 | 较高 | 较低 |
| 推荐程度 | 学习用 | 生产用 |

### 关键优势

- **代码简洁**: 使用高级 API，代码量更少
- **自动优化**: 模型自动包含分类头和损失函数
- **易于使用**: 无需手动处理 [CLS] token
- **完整保存**: 使用 `save_pretrained()` 保存完整模型
- **标准化**: 遵循 Hugging Face 最佳实践

## 环境要求

```bash
Python >= 3.7
PyTorch >= 1.8.0
transformers >= 4.0.0
datasets >= 2.0.0
pandas
tensorboard
tqdm
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch transformers datasets pandas tensorboard tqdm
```

### 2. 下载预训练模型

方法一：使用 Hugging Face CLI
```bash
pip install huggingface_hub
huggingface-cli download bert-base-chinese --local-dir pretrained_models/
```

方法二：使用 Python 代码
```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "bert-base-chinese"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
tokenizer = AutoTokenizer.from_pretrained(model_name)

model.save_pretrained("pretrained_models/")
tokenizer.save_pretrained("pretrained_models/")
```

方法三：手动下载
- 访问 https://huggingface.co/bert-base-chinese
- 下载所有文件到 `pretrained_models/` 目录

### 3. 数据准备

将原始数据文件 `online_shopping_10_cats.csv` 放入 `data/raw/` 目录，然后运行：

```bash
cd src
python process.py
```

这将完成：
- 读取原始 CSV 数据
- 过滤空值
- 划分训练集和测试集（8:2 比例，分层采样）
- 使用 BERT Tokenizer 进行分词和编码
- 保存处理后的数据到 `data/processed/`

### 4. 模型训练

```bash
cd src
python train.py
```

训练参数（可在 `config.py` 中修改）：
- **批次大小**: 64
- **序列长度**: 128
- **学习率**: 1e-6
- **训练轮数**: 15

训练过程中会：
- 显示训练进度条
- 自动保存最佳模型到 `models/`（完整模型，包括配置和分词器）
- 记录训练损失到 TensorBoard

### 5. 查看训练过程

```bash
tensorboard --logdir=logs
```

然后在浏览器中访问 `http://localhost:6006`

### 6. 模型评估

```bash
cd src
python evaluate.py
```

评估脚本会计算并输出测试集上的准确率。

### 7. 预测使用

```bash
cd src
python predict.py
```

交互式输入评论文本，模型会输出情感分类结果和置信度。

示例：
```
请输入评论，输入q、quit或exit退出
> 这个商品质量很好，非常满意！
正向评论，置信度为： 0.9567

请输入评论，输入q、quit或exit退出
> 质量太差了，完全不值这个价格
负向评论，置信度为： 0.9234
```

## 配置说明

主要配置项在 `src/config.py` 中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| BATCH_SIZE | 64 | 批次大小 |
| SEQ_LEN | 128 | 序列最大长度 |
| LEARNING_RATE | 1e-6 | 学习率（微调需要很小）|
| EPOCH | 15 | 训练轮数 |
| NUM_WORKERS | 4 | 数据加载线程数 |
| DEVICE | auto | 自动选择 GPU/CPU |
| PRETRAINED_DIR | pretrained_models/ | 预训练模型目录 |
| MODELS_DIR | models/ | 微调后模型保存目录 |

## 核心代码解析

### 模型加载（更简洁）

```python
# 项目 12（本项目）- 推荐方式
from transformers import AutoModelForSequenceClassification

model = AutoModelForSequenceClassification.from_pretrained(
    config.PRETRAINED_DIR,
    num_labels=2  # 二分类
).to(config.DEVICE)

# 项目 11 - 手动方式
from transformers import AutoModel
import torch.nn as nn

class ReviewModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(config.PRETRAINED_DIR)
        self.linear = nn.Linear(self.bert.config.hidden_size, 1)
    
    def forward(self, input):
        output = self.bert(**input)
        cls_hidden = output.last_hidden_state[:, 0, :]
        return self.linear(cls_hidden).squeeze(-1)
```

### 训练循环（更简洁）

```python
# 项目 12（本项目）- 自动计算损失
outputs = model(**batch)
loss = outputs.loss  # 模型自动计算损失
loss.backward()

# 项目 11 - 手动计算损失
outputs = model(batch)
loss_fn = nn.BCEWithLogitsLoss()
loss = loss_fn(outputs, labels)
loss.backward()
```

### 模型保存（更完整）

```python
# 项目 12（本项目）- 保存完整模型
model.save_pretrained(config.MODELS_DIR)
tokenizer.save_pretrained(config.MODELS_DIR)

# 项目 11 - 只保存权重
torch.save(model.state_dict(), config.MODELS_DIR/"model.pth")
```

### 预测（更简洁）

```python
# 项目 12（本项目）- 直接获取 logits
logits = model(**input).logits  # [batch_size, 2]
probabilities = torch.softmax(logits, dim=1)
positive_prob = probabilities[:, 1]  # 正向概率

# 项目 11 - 手动处理
output = model(input)  # [batch_size]
positive_prob = torch.sigmoid(output)
```

## 模型性能

在测试集上的性能指标：
- **准确率**: 约 90%+
- **数据集**: 10 个品类的商品评论
- **训练时间**: 约 15-30 分钟（GPU）

## 使用示例

### 在代码中使用模型

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# 加载模型和分词器
model_path = "../models"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

# 预测单条文本
input_text = "这个商品质量很好，物流也很快！"
inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=1)
    positive_prob = probabilities[0][1].item()

print(f"正向情感概率：{positive_prob:.2%}")

# 批量预测
texts = [
    "这个商品质量很好，物流也很快！",
    "质量太差了，完全不值这个价格",
    "还可以，符合预期"
]

inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=1)
    positive_probs = probabilities[:, 1].tolist()

for text, prob in zip(texts, positive_probs):
    sentiment = "正向" if prob > 0.5 else "负向"
    print(f"{text} -> {sentiment} ({prob:.2%})")
```

## 优势总结

### 相比项目 11 的优势

1. **代码更简洁**: 
   - 无需手动定义模型类
   - 无需手动添加分类头
   - 无需手动定义损失函数

2. **功能更完整**:
   - 自动包含分类头
   - 自动计算损失
   - 完整保存模型（包括配置）

3. **更易维护**:
   - 遵循 Hugging Face 最佳实践
   - 代码结构更清晰
   - 更容易扩展到多分类

4. **更好的兼容性**:
   - 与 Hugging Face Hub 完全兼容
   - 可以直接上传到 Hub
   - 可以使用 Pipeline API

### 适用场景

- ✅ 生产环境部署
- ✅ 快速原型开发
- ✅ 标准分类任务
- ✅ 需要上传到 Hugging Face Hub
- ❌ 需要自定义模型结构（使用项目 11）
- ❌ 学习 BERT 内部结构（使用项目 11）

## 数据来源

本项目使用的数据集为中文电商评论数据 `online_shopping_10_cats.csv`，包含：
- **review**: 评论文本
- **label**: 情感标签（0: 负面，1: 正面）
- **cat**: 商品类别（图书、平板、手机、水果、洗发水、热水器、蒙牛、衣服、计算机、酒店）

数据集涵盖 10 个商品类别的真实用户评论。

## 扩展方向

### 多分类情感分析

```python
# 修改为三分类（负面、中性、正面）
model = AutoModelForSequenceClassification.from_pretrained(
    config.PRETRAINED_DIR,
    num_labels=3  # 改为 3
)
```

### 使用 Pipeline API

```python
from transformers import pipeline

# 创建情感分析 pipeline
classifier = pipeline("sentiment-analysis", model="./models")

# 预测
result = classifier("这个商品质量很好！")
print(result)
# [{'label': 'LABEL_1', 'score': 0.9567}]
```

### 上传到 Hugging Face Hub

```python
from huggingface_hub import HfApi

# 登录
huggingface-cli login

# 上传模型
model.push_to_hub("your-username/chinese-sentiment-analysis")
tokenizer.push_to_hub("your-username/chinese-sentiment-analysis")
```

### 模型优化

- 使用混合精度训练（FP16）
- 使用梯度累积处理更大批次
- 使用学习率调度器（warmup + decay）
- 尝试其他预训练模型（RoBERTa, ALBERT, ELECTRA）
- 模型蒸馏和量化

## 与其他项目的关系

本项目是情感分析系列的最佳实践版本：

| 项目 | 模型 | 特点 | 推荐度 |
|------|------|------|--------|
| 项目 3 | LSTM | 传统序列模型 | ⭐⭐ 学习用 |
| 项目 4 | GRU | 简化的 LSTM | ⭐⭐ 学习用 |
| 项目 5 | RNN | 最基础的 RNN | ⭐ 学习用 |
| 项目 11 | BERT（手动） | 手动添加分类头 | ⭐⭐⭐ 学习用 |
| 项目 12 | BERT（自动）| 使用高级 API | ⭐⭐⭐⭐⭐ 生产用 |

建议学习路径：
1. 项目 3-5：理解传统序列模型
2. 项目 11：理解 BERT 和预训练模型
3. 项目 12：学习最佳实践和生产部署

## 技术栈

- **深度学习框架**: PyTorch
- **预训练模型**: 中文 BERT
- **NLP 库**: Hugging Face Transformers
- **数据处理**: Hugging Face Datasets, Pandas
- **可视化**: TensorBoard

## 注意事项

1. **预训练模型**: 首次运行前必须下载预训练模型
2. **数据预处理**: 运行训练前必须先执行 `process.py`
3. **学习率**: 微调预训练模型需要使用很小的学习率（1e-6）
4. **GPU 内存**: BERT 模型较大，建议使用 GPU 且至少 8GB 显存
5. **模型保存**: 使用 `save_pretrained()` 保存完整模型，包括配置和分词器
6. **num_labels**: 加载预训练模型时必须指定 `num_labels=2`

## 常见问题

### Q1: 为什么要使用 AutoModelForSequenceClassification？
A: 它自动添加分类头和损失函数，代码更简洁，是 Hugging Face 推荐的标准做法。

### Q2: 与项目 11 有什么区别？
A: 项目 11 手动添加分类头，适合学习；项目 12 使用高级 API，适合生产。

### Q3: 如何修改为多分类？
A: 在加载模型时设置 `num_labels=3`（或其他数字），并相应修改数据标签。

### Q4: 模型保存在哪里？
A: 完整模型保存在 `models/` 目录，包括权重、配置和分词器。

### Q5: 如何使用保存的模型？
A: 使用 `AutoModelForSequenceClassification.from_pretrained("./models")` 加载。

## 参考资料

- [Hugging Face Transformers 文档](https://huggingface.co/docs/transformers)
- [AutoModelForSequenceClassification API](https://huggingface.co/docs/transformers/model_doc/auto#transformers.AutoModelForSequenceClassification)
- [BERT 论文](https://arxiv.org/abs/1810.04805)
- [Hugging Face Datasets 文档](https://huggingface.co/docs/datasets)
- [BERT 中文预训练模型](https://huggingface.co/bert-base-chinese)

## 许可证

本项目仅供学习和研究使用。

预训练模型的使用需遵守相应的许可证（通常为 Apache 2.0）。

## 联系方式

如有问题或建议，欢迎提出 Issue。