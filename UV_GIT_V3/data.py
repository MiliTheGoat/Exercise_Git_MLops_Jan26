import torch

def corrupt_mist_v1(batch_size):
    data_dir = "data/corruptmnist_v1"
    train_data = []
    train_labels = []
    for i in range(6):
        train_data.append(torch.load(f"{data_dir}/train_images_{i}.pt"))
        train_labels.append(torch.load(f"{data_dir}/train_target_{i}.pt"))
    train_data = torch.cat(train_data)
    train_labels = torch.cat(train_labels)
    test_data = torch.load(f"{data_dir}/test_images.pt")
    test_labels = torch.load(f"{data_dir}/test_target.pt")  
    return train_data, train_labels, test_data, test_labels

if __name__ == "__main__":
    train_data, train_labels, test_data, test_labels = corrupt_mist_v1()
    print(f"Train data shape: {train_data.shape}")
    print(f"Train labels shape: {train_labels.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Test labels shape: {test_labels.shape}")