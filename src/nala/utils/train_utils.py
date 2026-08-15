class DistributedWeightedSampler(DistributedSampler):
    def __init__(
        self,
        dataset,
        weights,
        num_replicas=None,
        rank=None,
        num_samples=None,
        replacement=True,
        generator=None,
    ):
        super(DistributedWeightedSampler, self).__init__(
            dataset, num_replicas, rank, shuffle=False
        )
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        self.generator = generator

        self.num_samples = (
            int(len(self.weights)) if num_samples is None else num_samples
        )

        self.num_samples_per_replica = int(
            math.ceil(self.num_samples / self.num_replicas)
        )

    def __iter__(self):

        g = torch.Generator()
        if self.generator is None:
            g.manual_seed(self.seed + self.epoch)
        else:
            g = self.generator

        global_indices = torch.multinomial(
            self.weights, self.num_samples, self.replacement, generator=g
        ).tolist()

        total_size = self.num_samples_per_replica * self.num_replicas
        if len(global_indices) < total_size:
            padding = global_indices[: (total_size - len(global_indices))]
            global_indices += padding
        else:
            global_indices = global_indices[:total_size]

        assert len(global_indices) == total_size
        indices = global_indices[self.rank : total_size : self.num_replicas]

        assert len(indices) == self.num_samples_per_replica

        return iter(indices)

    def __len__(self):
        return self.num_samples_per_replica
