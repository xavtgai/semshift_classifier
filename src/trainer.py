import copy

import numpy as np
import torch
from loguru import logger
from tqdm import tqdm


class Trainer:
    def __init__(
        self, model, optimizer, criterion, train_dataloader, test_dataloader, num_training_epochs, device='cpu'
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.num_training_epochs = num_training_epochs
        self.best_model = self.model
        self.threshold = 0.5

    def loop(self, dataloader, train=True):
        losses = []

        for batch in tqdm(dataloader, desc='Train' if train else 'Test'):
            if train:
                self.model.train()
                self.optimizer.zero_grad()
            else:
                self.model.eval()

            sources, targets = batch[0].to(self.device), batch[1].to(self.device)

            if train:
                predictions = self.model(sources, targets)
            else:
                with torch.no_grad():
                    predictions = self.model(sources, targets)

            loss = self.criterion(predictions, batch[2].to(self.device))

            if train:
                loss.backward()
                self.optimizer.step()

            losses.append(loss.item())

        return losses

    def train(self):
        best_test_loss = 100  # TODO: prettify

        mean_train_losses = []
        mean_test_losses = []

        for epoch in range(self.num_training_epochs):
            test_losses = self.loop(self.test_dataloader, train=False)
            train_losses = self.loop(self.train_dataloader)

            mean_train_losses.append(np.mean(train_losses))
            mean_test_losses.append(np.mean(test_losses))

            logger.info(f'Epoch {epoch}, train_loss {mean_train_losses[-1]}, test_loss {mean_test_losses[-1]}')

            if mean_test_losses[-1] < best_test_loss:
                self.best_model = copy.deepcopy(self.model)
                best_test_loss = mean_test_losses[-1]

        return self.best_model, mean_train_losses, mean_test_losses

    def evaluate(self) -> None:
        raw_preds = []
        processed_preds = []
        true_marks = []

        for source, target, y in self.test_dataloader:
            pred = self.best_model(source.to(self.device), target.to(self.device)).cpu()
            raw_pred = torch.nn.functional.softmax(pred).cpu().detach().numpy()[:, 1]
            raw_pred = raw_preds.extend((raw_pred > self.threshold).astype(int))

            processed_preds.extend(list(pred.detach().numpy()[:, 1]))
            true_marks.extend(y.detach().numpy())
        return raw_preds, processed_preds, true_marks
