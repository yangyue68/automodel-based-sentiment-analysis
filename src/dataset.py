
import torch
import config
from datasets import load_from_disk
from torch.utils.data import DataLoader

def get_dataloader(train=True):
    path = config.PROCESSED_DIR/"train" if train else config.PROCESSED_DIR/"test"
    dataset = load_from_disk(path)
    dataset.set_format(type="torch")
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=train,num_workers=config.NUM_WORKERS)


if __name__ == '__main__':
    train_dataloader = get_dataloader()
    test_dataloader = get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))
    for batch in train_dataloader:
        for k,v in batch.items():
            print(k,"----------------->",batch[k].shape)
        break
