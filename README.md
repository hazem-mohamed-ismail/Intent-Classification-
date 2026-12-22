# Banking77 Intent Classification
 
DSC 311 · NLP project 11 · Five students
 
A customer writes “Where is my new card?” The classifier chooses one of 77 banking intents and shows its confidence. It only understands the labels in the dataset. It cannot check an account or detect every unrelated question.
 
## Saved models
 
[Download the saved models from Google Drive](https://drive.google.com/drive/folders/1_DwdQyRDGZ55ZSViYRGzIZGF8zdg5RCB?usp=sharing)
 
Download the folder contents into `models/` in the project root, keeping the subfolder names unchanged.
 
## Run locally
 
Use Python 3.13 and open PowerShell in the project folder. With the [saved models](#saved-models) in `models/`, you can run the app without training. To train them yourself, follow the notebook steps below first.
 
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```
 
Open [the classifier](http://127.0.0.1:8000/) or [Swagger UI](http://127.0.0.1:8000/docs). Wait for startup to complete. Stop the server with Ctrl+C.
 
- `GET /health` lists available models and the default. Each predictor loads once during startup.
- `POST /predict` accepts an English request of 1–500 characters. Omit `model` to use the validation winner. The output contains the predicted label and confidence.
- The page waits 400 ms after typing and cancels requests when input changes. Try “My card was stolen” and “How do I change my PIN?” Use fictional messages.
 
```json
{"text":"Where is my new card?","model":"roberta"}
```
 
## Data and notebooks
 
Source — [PolyAI Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data). This variant keeps all 77 classes and the complete original test set. We collapsed whitespace and compared lowercased messages. We removed four duplicates and seven train/test overlaps from the training pool. Test labels were used only for final scoring and error analysis.
 
| Split | Requests | Purpose |
| --- | ---: | --- |
| Training | 8,992 | Fit model weights |
| Validation | 1,000 | Choose regularization and the best epoch |
| Test | 3,080 | Final results, 40 examples per intent |
 
The median training message has 10 words. The smallest class has 32 examples and the largest has 168. Stratified splitting keeps similar class proportions in training and validation.
 
![Training examples per class and word counts](docs/distribution.png)
 
Open the notebooks in VS Code with the Jupyter extension. Select the environment where you installed the requirements. Run Part 1 of notebook 00, then notebooks 01–05, then Part 2 of notebook 00 for comparison, quantization and LIME. Model downloads require internet the first time. The training run used PyTorch 2.8 with CUDA 12.6 on an RTX 3050 laptop GPU. CPU training is supported but takes longer.
 
| Order | Notebook | Starting model |
| --- | --- | --- |
| 00 | [Data and baseline](notebooks/00_data_baseline.ipynb) | TF-IDF and logistic regression |
| 01 | [MiniLM](notebooks/01_minilm.ipynb) | sentence-transformers/all-MiniLM-L6-v2 |
| 02 | [ELECTRA](notebooks/02_electra.ipynb) | google/electra-small-discriminator |
| 03 | [DistilBERT](notebooks/03_distilbert.ipynb) | distilbert/distilbert-base-uncased |
| 04 | [BERT](notebooks/04_bert.ipynb) | google-bert/bert-base-uncased |
| 05 | [RoBERTa](notebooks/05_roberta.ipynb) | FacebookAI/roberta-base |
 
We kept words like “not” because they can reverse the meaning. The baseline counts individual words and pairs, giving less weight to common terms. Validation accuracy was 84.5%, 88.4% and 88.8% for C values 1, 5 and 20. We selected 20.
 
Each encoder uses its own tokenizer and the same saved split, seed 42, maximum 48 tokens, batch size 32 and four epochs. We average the token vectors while ignoring padding. A linear layer maps each message to 77 scores. We fine-tune the full encoder with AdamW at 0.00003 and the new head at 0.001. We keep the checkpoint with highest validation accuracy. GPU results may vary slightly between runs.
 
## Results
 
| Model | Validation | Test accuracy | Precision | Recall | F1 | MB | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 88.80% | 89.09% | 89.55% | 89.09% | 89.08% | 11.28 | 4.88 |
| minilm | 92.00% | 93.60% | 93.97% | 93.60% | 93.63% | 91.93 | 11.04 |
| electra | 87.90% | 87.76% | 88.41% | 87.76% | 87.77% | 54.98 | 14.36 |
| distilbert | 91.30% | 92.73% | 93.05% | 92.73% | 92.73% | 266.65 | 29.49 |
| bert | 91.70% | 93.70% | 93.96% | 93.70% | 93.72% | 439.14 | 251.45 |
| roberta | 92.60% | 93.51% | 93.75% | 93.51% | 93.52% | 503.67 | 59.29 |
| roberta_int8 | 90.90% | 91.98% | 92.24% | 91.98% | 91.96% | 247.21 | 37.58 |
 
Precision, recall and F1 are macro averages. Accuracy counts all correct requests. Confusion matrices appear in the notebooks. Storage includes tokenizer files. CPU latency is the median of 100 single requests after warm-up on an Intel Core 5 210H with two threads. INT8 reuses trained weights.
 
![Model comparison](docs/comparison.png)
 
**roberta** won on validation and reached **93.51%** test accuracy, a difference of +4.42 percentage points versus the baseline. The highest test score among the original six was 93.70% (bert). The smallest original model was baseline at 11.28 MB and the fastest was baseline at 4.88 ms.
 
MiniLM is a useful option for a laptop. It classified only three fewer test requests correctly than BERT while using about one fifth of its storage. BERT's latency was unusually high in this run. Hardware load can change these times, so repeat the benchmark before making a deployment decision.
 
ELECTRA scored below the baseline. Its validation accuracy rose from 70.5% to 87.9% and was still rising in epoch four. The baseline can already recognize distinctive word pairs. A longer training budget for all five models would help check whether ELECTRA closes that gap. This experiment does not establish the cause.
 
### Quantization
 
We stored the encoder's linear weights as 8-bit integers. This changed size by -256.46 MB (-50.9%), latency by -21.71 ms and accuracy by -1.53 percentage points. The word embeddings and classifier remain in floating point. The page lets you compare both versions.
 
### Error analysis
 
The baseline confused `verify_my_identity` with `why_verify_my_identity` six times. Both involve verification, but one asks how and the other asks why. A frequent error for roberta was predicting `transfer_timing` for `balance_not_updated_after_bank_transfer` (5 times). One example was “How long does it take for an international transfer into my account?”. RoBERTa misclassified 200 requests. Collecting more paired examples of these two intents would help test whether the model learns their difference.
 
## Explaining predictions
 
LIME removes different combinations of words and checks how the prediction changes. Green supports the predicted intent and orange works against it. The weights describe a local approximation. Low R² means the explanation may be unreliable.
 
### Correct prediction
 
> I still have not received my new card, I ordered over a week ago.
 
The true intent was `card_arrival`. The model predicted `card_arrival` with a score of 100.0%. The three largest local weights were **card** (+0.308), **week** (+0.159), **my** (+0.129). Local R² was 0.71.
 
![Word weights for the correct prediction](docs/lime_correct.png)
 
### Incorrect prediction
 
> How long does a card delivery take?
 
The true intent was `card_arrival`. The model predicted `card_delivery_estimate` with a score of 95.9%. The three largest local weights were **long** (+0.543), **How** (+0.311), **delivery** (+0.308). Local R² was 0.77.
 
![Word weights for the incorrect prediction](docs/lime_incorrect.png)
 
The word “week” helped identify an overdue card in the correct example. In the error, “How long” points to a delivery estimate even though the dataset uses the arrival label. A request can reasonably fit both categories. Confidence can be high even when the label is wrong.
 
## Suggested responsibilities
 
| Member | Work to explain |
| --- | --- |
| 1 | Data cleaning, baseline and MiniLM |
| 2 | ELECTRA, evaluation metrics and confusion matrices |
| 3 | DistilBERT, model comparison and error analysis |
| 4 | BERT, FastAPI and live page |
| 5 | RoBERTa, LIME, quantization and documentation |
 
These are proposed roles. Each member should record their actual contribution.
 
