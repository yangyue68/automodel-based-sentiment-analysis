import config
from datasets import load_dataset,ClassLabel
from transformers import AutoTokenizer
def process():
    print("开始处理数据")
    #读取原始数据
    #这个数据用来在预训练模型上进行微调，生成词表就不是用这个文件了
    dataset = load_dataset("csv",data_files=str(config.RAW_DIR/"online_shopping_10_cats.csv"))["train"]

    #处理数据
    dataset = dataset.filter(lambda x:x["review"] is not None)
    dataset = dataset.remove_columns(["cat"])

    #划分数据集
    dataset = dataset.cast_column("label",ClassLabel(names=["negative","positive"]))
    #这里转换label的作用是：
    # 1.将label从0/1转换为negative/positive，后面可以实现将negative/positive转换为0/1，也可以将0/1转换为negative/positive
    # 2.将label转换为ClassLabel类型，因为stratify_by_column要求输入为ClassLabel类型

    print(dataset.features["label"].int2str(0))
    dataset_dict = dataset.train_test_split(test_size=0.2,stratify_by_column="label")
    print(dataset_dict)


    # #分词器
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_DIR)

    print(tokenizer)
    

    #生成训练数据和测试数据
    def tokenize_function(examples):
        inputs=tokenizer(examples["review"],padding="max_length",truncation=True,max_length=config.SEQ_LEN,return_tensors="pt")
        inputs["labels"]=examples["label"]
        return inputs
    
    dataset_dict = dataset_dict.map(tokenize_function,batched=True,remove_columns=["review","label"])

    
    #保存处理后的数据集
    dataset_dict.save_to_disk(config.PROCESSED_DIR)

    print("数据处理完成")


if __name__ == '__main__':
    process()
