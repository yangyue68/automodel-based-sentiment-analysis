import torch
import config
from transformers import AutoTokenizer,AutoModelForSequenceClassification
def predict_batch(model,input):
    #input:{"input_ids":[batch_size,seq_len],"attention_mask":[batch_size,seq_len]}
    input={k:v.to(config.DEVICE) for k,v in input.items()}
    logits=model(**input).logits
    #logits:[batch_size,2]
    probabilities = torch.softmax(logits, dim=1)
    return probabilities[:, 1].tolist()  # 正向概率

def predict(input_text, tokenizer, model):
    input=tokenizer(input_text,max_length=config.SEQ_LEN,padding="max_length",truncation=True,return_tensors="pt").to(config.DEVICE)
    outputs=predict_batch(model,input)
    #outputs:[batch_size]
    return outputs[0]


def run_predict():
    #分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR)
    #模型
    model = AutoModelForSequenceClassification.from_pretrained(config.MODELS_DIR).to(config.DEVICE)
    model.eval()

    while True:
        print("请输入评论，输入q、quit或exit退出")
        input_text=input(">")
        if input_text in ["exit","quit","q"]:
            print("感谢使用，欢迎下次再来")
            break
        if input_text.strip()=="":
            continue

        result=predict(input_text,tokenizer,model)

        if(result>0.5):
            print("正向评论，置信度为：",result)
        else:
            print("负向评论，置信度为：", 1-result)


if __name__ == '__main__':
    run_predict()