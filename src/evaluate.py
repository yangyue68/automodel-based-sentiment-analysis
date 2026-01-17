import torch
from tqdm import tqdm
from dataset import get_dataloader
import config
from transformers import AutoModelForSequenceClassification
from predict import predict_batch
def run_evaluate():
    #模型
    model=AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR)
    model.to(config.DEVICE)
    model.eval()
    #测试集
    test_dataloader = get_dataloader(train=False)

    acc_count=0
    total_count=0
    for batch in tqdm(test_dataloader,desc="评估进度"):
        batch={k:v.to(config.DEVICE) for k,v in batch.items()}
        labels = batch["labels"].to(config.DEVICE)
        labels = labels.tolist()
        outputs = predict_batch(model,batch)
        for o, t in zip(outputs, labels):
            if o>0.5:
                o=1
            else:
                o=0
            if o==t:
                acc_count+=1
            total_count+=1
    print(f"预测准确率：",acc_count/total_count)


if __name__ == '__main__':
    run_evaluate()