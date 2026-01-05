# classificador-defeitos-parafusos
Classificador de defeitos em parafusos com CNN (PyTorch), dataset público, métricas (acurácia, F1), e inferência.
Classificador de Defeitos em Parafusos (Visão Computacional)
Este projeto treina e avalia um modelo de deep learning (transfer learning com ResNet18) para classificar imagens de parafusos em duas classes: “normal” e “defeituoso”. O dataset base é o MVTec AD (classe “screw”).

Dataset: MVTec Anomaly Detection (classe “screw”)

www.mvtec.com

Foco: Estágio em IA — visão computacional, classificação de imagens, boas práticas de projeto (reprodutibilidade, métricas, README claro).

Resultados esperados
Acurácia de validação acima de 90% em um split simples (pode variar conforme semente de aleatoriedade).
Relatório de classificação (precision, recall, f1-score) e matriz de confusão.
Script de inferência para novas imagens.
Estrutura de pastas
classificador-defeitos-parafusos/
│
├─ data/
│  ├─ raw/                  # dados brutos (MVTec AD - screw)
│  ├─ processed/
│  │  ├─ train/
│  │  │  ├─ normal/
│  │  │  └─ defect/
│  │  ├─ val/
│  │  │  ├─ normal/
│  │  │  └─ defect/
│  │  └─ test/
│  │     ├─ normal/
│  │     └─ defect/
│  └─ samples/              # 2–3 imagens exemplo para README
│
├─ src/
│  ├─ train.py
│  ├─ eval.py
│  ├─ predict.py
│  └─ utils.py
│
├─ requirements.txt
├─ README.md
└─ LICENSE
Requisitos
Python 3.10+
PyTorch, torchvision, scikit-learn, matplotlib, pillow, tqdm Instalação:
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows PowerShell
pip install -r requirements.txt
requirements.txt (copie para o arquivo)

torch
torchvision
scikit-learn
matplotlib
pillow
tqdm
numpy
Preparação dos dados
Baixe o MVTec AD e extraia apenas a classe screw.
Crie as pastas processed/train, processed/val e processed/test.
Separe as imagens em:
normal: imagens sem defeito
defect: imagens com defeito (você pode agrupar todas as subcategorias de defeito em “defect”) Sugestão de split: 70% train, 15% val, 15% test.
Dica: você pode escrever um pequeno script (opcional) para mover/copiar as imagens do “raw” para “processed”, mantendo a proporção.

Treinamento
src/train.py 
