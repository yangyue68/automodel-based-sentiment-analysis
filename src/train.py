import torch
import config
import dataset
from torch import nn
from torch.utils import tensorboard
import time
from tqdm import tqdm
from transformers import AutoTokenizer,AutoModelForSequenceClassification
def train_one_epoch(train_dataloader, model, optimizer,epoch):
    total_loss = 0
    description="第{}轮训练中".format(epoch)
    for batch in tqdm(train_dataloader,desc=description):
        batch={k:v.to(config.DEVICE) for k,v in batch.items()}
        optimizer.zero_grad()
        labels=batch["labels"]
        outputs = model(**batch)
        #转换为float类型
        labels = labels.to(dtype=torch.float32)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_dataloader)
def train():
    #模型
    model = AutoModelForSequenceClassification.from_pretrained(config.PRETRAINED_DIR).to(config.DEVICE)

    #数据
    train_dataloader = dataset.get_dataloader()


    #优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    #日志记录器
    writer = tensorboard.SummaryWriter(config.LOGS_DIR/time.strftime("%Y%m%d-%H%M%S"))
    best_loss = float("inf")
    for epoch in range(1,1+config.EPOCH):
        print(f"=======================EPOCH {epoch}==========================")
        loss=train_one_epoch(train_dataloader,model,optimizer,epoch)
        print(f"loss: {loss}")
        writer.add_scalar("loss",loss,epoch)
        if loss < best_loss:
            best_loss = loss
            model.save_pretrained(config.MODELS_DIR)

    writer.close()

if __name__ == '__main__':
    train()
