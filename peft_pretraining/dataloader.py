import itertools

import torch
from torch.utils.data import IterableDataset, get_worker_info


class PreprocessedIterableDataset(IterableDataset):
    def __init__(self, data, tokenizer, batch_size, max_length):
        super().__init__()
        self.data = data
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is None:
            # If no worker_info is provided, we are not using DataLoader workers, so yield all data
            iter_data = iter(self.data)
        else:
            # If using DataLoader workers, yield a subset of the data for this worker
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            iter_data = itertools.islice(self.data, worker_id, None, num_workers)

        batch = []
        for example in iter_data:
            # 【修复】检查数据是否已经被 tokenize 过
            if "input_ids" in example:
                # 已经 tokenize 过的数据，直接使用
                input_ids = example["input_ids"]
                attention_mask = example.get("attention_mask")
                
                # 确保是 tensor
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.tensor(input_ids, dtype=torch.long)
                if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
                    attention_mask = torch.tensor(attention_mask, dtype=torch.long)
                
                # 截断或填充到 max_length
                if len(input_ids) > self.max_length:
                    input_ids = input_ids[:self.max_length]
                    if attention_mask is not None:
                        attention_mask = attention_mask[:self.max_length]
                elif len(input_ids) < self.max_length:
                    pad_len = self.max_length - len(input_ids)
                    pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                    input_ids = torch.cat([input_ids, torch.full((pad_len,), pad_token_id, dtype=torch.long)])
                    if attention_mask is not None:
                        attention_mask = torch.cat([attention_mask, torch.zeros(pad_len, dtype=torch.long)])
                
                if attention_mask is None:
                    attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
                
                tokenized_example = {
                    "input_ids": input_ids.unsqueeze(0),
                    "attention_mask": attention_mask.unsqueeze(0),
                }
            else:
                # 原始文本数据，需要 tokenize
                text = example.get("text") or example.get("sentence") or ""
                tokenized_example = self.tokenizer(
                    text,
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
            
            batch.append(tokenized_example)

            if len(batch) == self.batch_size:
                yield self._format_batch(batch)
                batch = []

        if batch:
            yield self._format_batch(batch)

    def _format_batch(self, batch):
        input_ids = torch.stack([item["input_ids"].squeeze(0) for item in batch])
        attention_mask = torch.stack([item["attention_mask"].squeeze(0) for item in batch])
        return {"input_ids": input_ids, "attention_mask": attention_mask}
