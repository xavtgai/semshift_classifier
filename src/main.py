from pathlib import Path

import numpy as np
import json
import torch
import typer
from loguru import logger
from sklearn.metrics import classification_report, roc_auc_score
from src.models import ShiftClassifier
from src.settings import InferenceSettings, InferenceServerSettings, TrainSettings
from src.trainer import Trainer
from src.utils import prepare_inference_data, prepare_inference_server_data, prepare_training_data, write_line_plot
from tqdm import tqdm
from aiohttp import web

torch.manual_seed(42)

np.random.seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

app = typer.Typer()


@app.command()
def train():
    experiment_settings = TrainSettings()  # TODO: move to configs
    train_dataloader, test_dataloader, class_weight = prepare_training_data(experiment_settings)

    classifier = ShiftClassifier(model_dim=512)  # TODO: do not hardcode such values, extract them from model config
    classifier.to(experiment_settings.device)

    loss_func = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weight), label_smoothing=0.1)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=experiment_settings.learning_rate)

    trainer = Trainer(
        model=classifier,
        optimizer=optimizer,
        criterion=loss_func,
        train_dataloader=train_dataloader,
        test_dataloader=test_dataloader,
        num_training_epochs=experiment_settings.num_training_epochs,
    )

    best_model, mean_train_losses, mean_test_losses = trainer.train()

    raw_preds, processed_preds, true_marks = trainer.evaluate()

    logger.info(f'Classification report:\n{classification_report(raw_preds, true_marks)}')
    # logger.info(f'ROC-AUC: {round(roc_auc_score(true_marks, processed_preds), 2)}')

    torch.save(best_model, f'{experiment_settings.trained_model_dir / experiment_settings.trained_model_name}.pt')

    write_line_plot(mean_train_losses, 'Train loss', 'Epoch', 'Loss', Path('images/train_loss.png'))
    write_line_plot(mean_test_losses, 'Test loss', 'Epoch', 'Loss', Path('images/test_loss.png'))


@app.command()
def inference() -> None:
    inference_settings = InferenceSettings()

    classifier = torch.load(inference_settings.classifier_checkpoint_path, map_location=torch.device('cpu'))
    inference_data, dataloader = prepare_inference_data(inference_settings)

    predictions = []
    for batch in tqdm(dataloader):
        predictions.extend(classifier(batch[0], batch[1]).cpu().detach().numpy())

    normalized_predictions = torch.nn.functional.softmax(torch.tensor(predictions)).numpy()
    inference_data['rank_0'] = normalized_predictions[:, 0]
    inference_data['rank_1'] = normalized_predictions[:, 1]

    inference_data.to_csv(inference_settings.processed_data_path, index=False, compression='gzip')

def run_inference_on_samples(request) -> None:
    inference_server_settings = InferenceServerSettings()
    
    sense_1 = request.rel_url.query['sense_1']
    sense_2 = request.rel_url.query['sense_2']

    try:
        sense_1 = eval(sense_1)
        sense_2 = eval(sense_2)
    except Exception as E:
        pass
    
    logger.info(f'Got an inference request for |{sense_1}| and |{sense_2}|, {type(sense_1)}')
    
    # classifier = torch.load(inference_server_settings.classifier_checkpoint_path, map_location=torch.device('cpu'))
    classifier_state_dict = torch.load(inference_server_settings.classifier_checkpoint_path, map_location=torch.device('cpu'))
    classifier = ShiftClassifier(512)
    classifier.load_state_dict(classifier_state_dict)
    classifier.eval()

    dataloader = prepare_inference_server_data(inference_server_settings, sense_1, sense_2)
    predictions = []
    for batch in tqdm(dataloader):
        predictions.extend(classifier(batch[0], batch[1]).cpu().detach().numpy())
    
    normalized_predictions = torch.nn.functional.softmax(torch.tensor(predictions)).numpy()
    proba_for_rank_0 = [float(d) for d in normalized_predictions[:, 0]]
    proba_for_rank_1 = [float(d) for d in normalized_predictions[:, 1]]

    logger.info(f'Results: {proba_for_rank_1}')
    
    return web.json_response(status=200, text=json.dumps(
				{
                    'sense_1': sense_1,
                    'sense_2': sense_2,
					'proba_for_rank_0': proba_for_rank_0,
                    'proba_for_rank_1': proba_for_rank_1
				}
			))

@app.command()
def server() -> None:
    logger.info('Starting server...')
    server_app = web.Application(debug=True)
    server_app.add_routes([web.get('/inference', run_inference_on_samples)])
    web.run_app(server_app, port=8099)


if __name__ == '__main__':
    app()
