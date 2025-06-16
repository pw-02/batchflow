class Batch:
    def __init__(self, batch_id):
        self.batch_id = batch_id
        # Add whatever metadata you like here
    def __repr__(self):
        return f"Batch({self.batch_id})"

partition_batches = {}
num_partitions = 10
num_epochs = 3

for part in range(num_partitions):
    partition_batches[part] = {}
    for epoch in range(num_epochs):
        batch_list = [Batch(f"p{part}_e{epoch}_b{i}") for i in range(5)]  # e.g., 5 batches per set
        partition_batches[part][epoch] = batch_list

# Access all batches for partition 2, epoch 1:
all_batches = partition_batches[2][1]
