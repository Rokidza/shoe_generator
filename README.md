# Edges2Shoes

Kostur projekta za generiranje realističnih fotografija cipela iz prikaza rubova (skica). Primarni pristup je uvjetovani difuzijski model, uz opcionalni pix2pix GAN kao alternativu.

**Status:** samo struktura i potpisi funkcija. Funkcije namjerno podižu `NotImplementedError`; treniranje, testiranje i demonstracija još nisu implementirani.

## Struktura

```text
edges2shoes/
├── data/                    # raw/, processed/
├── datasets/                # Dataset, preprocessing, sampling
├── models/                  # BaseModel, diffusion, GAN, build_model
├── evaluation/              # MAE, SSIM, LPIPS
├── utils/                   # config, checkpoint, visualization
├── configs/config.yaml
├── notebooks/data_analysis.ipynb
├── outputs/                 # checkpoints/, samples/, logs/
├── tests/                   # unit test placeholders
├── train.py
├── validation.py
├── test.py
├── demo.py
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

## Postavljanje okruženja

Preporuka: Python 3.10+ i virtualno okruženje. Ovisnosti za PyTorch (osobito GPU/CUDA) prilagoditi sustavu.

```bash
python -m venv .venv
```

Aktivacija na Linuxu/macOS-u: `source .venv/bin/activate`.
Na Windows PowerShellu: `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install -r requirements.txt
```

Dataset: [Edges2Shoes na Kaggleu](https://www.kaggle.com/datasets/balraj98/edges2shoes-dataset). Nakon preuzimanja smjestiti ga u `data/raw/`. Podaci i checkpointi nisu dio repozitorija.

## Predložena zajednička sučelja

- `Edges2ShoesDataset` vraća `(edges, target)` kao dva RGB tenzora oblika `(C, H, W)`; DataLoader ih grupira u `(B, C, H, W)`.
- `Sample` je putanja do izvornog primjera; format učitavanja i odvajanja parova treba potvrditi prema stvarnom datasetu.
- Predloženi raspon modelskih tenzora je `[-1, 1]`. MAE i SSIM računati u zajedničkom dogovorenom rasponu (predloženo `[0, 1]`), LPIPS prema zahtjevima odabranog modela. Prostorne transformacije moraju biti sinkronizirane za rubove i fotografije.
- Ključevi podjele: `train`, `validation`, `test`. Podjele moraju biti međusobno disjunktne, reproducibilne i neovisne o modelu.
- `BaseModel.generate(edges)` vraća generirane fotografije u modelskom rasponu; `training_step(batch, optimizers)` obavlja ažuriranje parametara i vraća imenovane skalarne gubitke.
- `configure_optimizers(config)` vraća rječnik optimizatora. `config` označava cijelu učitanu YAML konfiguraciju.
- `compute_metrics` vraća rječnik s ključevima `mae`, `ssim`, `lpips`. Agregacija u validaciji i testiranju treba biti ponderirana brojem primjera, uključujući posljednji nepotpuni batch.
- `train.py` poziva `validation.validate` tijekom treniranja; `test.py` koristi izdvojeni testni skup tek nakon odabira modela.

## Podjela zadataka

| Član | Datoteke |
|---|---|
| Ivan Bušljeta | `datasets/dataset.py`, `datasets/preprocessing.py`, `notebooks/data_analysis.ipynb` |
| Nela Štubelj | `models/base_model.py`, `models/diffusion.py`, opcionalno `models/gan.py` |
| Vice Sladoljev | `datasets/sampling.py` |
| Roko Peran | `train.py`, `utils/checkpoint.py`, `utils/config.py`, `configs/config.yaml` |
| Filip Marković | `evaluation/metrics.py`, `validation.py`, `test.py`, `utils/visualization.py` |
| Antonio Vito Šprljan | `demo.py`, `models/__init__.py`, `README.md`, integracija |

Svaki član može dodati odgovarajuće testove u `tests/`. Testovi su za sada označeni kao `skip`; ukloniti oznaku nakon implementacije.

## Predviđene naredbe nakon implementacije

```bash
python train.py
python test.py
python demo.py
python -m pytest
```

`validation.py` je modul koji poziva `train.py`, ne zasebna CLI skripta.

## TODO prije integracije

- Potvrditi format dataseta, službene podjele i zajedničke transformacije.
- Dogovoriti arhitekturu, hiperparametre i kriterij odabira najboljeg modela.
- Popuniti funkcije označene `TODO` i ukloniti `NotImplementedError` iz konkretnih implementacija.
- Implementirati testove, potvrditi ovisnosti i zaključati kompatibilne verzije.

Konfiguracija sadrži ilustrativne početne vrijednosti; one nisu konačne eksperimentalne postavke.
