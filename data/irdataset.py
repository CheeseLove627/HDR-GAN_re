from dataset import BaseDataset

class ir_dataset(BaseDataset):
    def __init__(self, filename, logger):
        super().__init__(filename, logger)
        # Additional initialization if needed

    def __len__(self):
        # Implement the logic to return the length of the dataset
        return super().__len__()

    def __getitem__(self, index):
        # Implement the logic to return a data pair (data[index], label[index])
        return super().__getitem__(index)

    @staticmethod 
    def collate_fn(batch_data):
        # Implement the logic to preprocess batch_data
        return BaseDataset.collate_fn(batch_data)

    def __read_data(self):
        # Implement the logic to read data from the file
        super().__read_data()

    def __preprocess_data(self):
        # Implement the logic to preprocess the data
        super().__preprocess_data()