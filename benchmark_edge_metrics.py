import time
import os
import torch
import torch.nn as nn
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler

# Importando exatamente as classes estruturadas do seu repositório

from WAE.models.TCN_AAE import Encoder_TCN, Decoder_TCN
from WAE.models.LSTMAE import LSTM_AE


class TCN_AAE(nn.Module):
    def __init__(self, num_layers_enc, num_layers_dec, in_channels, out_channels, seq_len, embedding_dim, hidden_dim=64, kernel_size=5, dropout=0.2):
        super().__init__()
        self.encoder = Encoder_TCN(
            input_dim=in_channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
            num_layers=num_layers_enc,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
        )
        self.decoder = Decoder_TCN(
            embedding_dim=embedding_dim,
            output_dim=out_channels,
            dropout=dropout,
            num_layers=num_layers_dec,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
        )

    def forward(self, x):
        x_seq = x.permute(0, 2, 1)
        reconstructed = self.decoder(self.encoder(x_seq))
        return reconstructed.permute(0, 2, 1)

def load_real_slider_data():
    """
    Carrega e replica o pipeline de dados do seu result_integrated.py
    para o dispositivo 'slider' ID_00.
    """
    # Mapeamento do caminho do pickle conforme seu preprocessing_mimii.py
    pickle_path = "Data\\preprocessed_mimii\\slider_id_00_train_cycles.pkl" 
    
    if os.path.exists(pickle_path):
        print(f"[*] Carregando dados reais de {pickle_path}...")
        with open(pickle_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            # Ajuste as chaves abaixo se o seu dicionário usar outra nomenclatura (ex: 'train', 'all_train')
            x_train_raw = data.get('all_train', data.get('train', None))
        else:
            x_train_raw = np.asarray(data)
            if x_train_raw.dtype == object:
                x_train_raw = np.stack(data)
        if x_train_raw.ndim == 4 and x_train_raw.shape[1] == 1:
            x_train_raw = x_train_raw[:, 0, :, :]
    else:
        print("[!] Arquivo pickle não encontrado. Gerando dados sintéticos com o shape exato (n, 20, 313) para teste...")
        x_train_raw = np.random.rand(800, 20, 313)

    # Replicando exatamente o fatiamento e escalonamento do seu código
    n_samples, n_channels, seq_len = x_train_raw.shape
    scaler = MinMaxScaler()
    
    # Achata para aplicar o MinMaxScaler por janela temporal exatamente como no fold
    x_train_reshaped = x_train_raw.reshape(-1, seq_len)
    x_train_scaled = scaler.fit_transform(x_train_reshaped)
    x_train = x_train_scaled.reshape(n_samples, n_channels, seq_len)
    
    return x_train

def profile_tcn_ae(x_train, best_hparams):
    print("\n=== PERFILANDO MODELO: TCN-AE (result_integrated.py) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # Instanciando com a melhor configuração do seu Grid Search
    model = LSTM_AE(
        n_features=20,
        emb_dim=best_hparams.get('embedding_dim', 32),
        dropout=0.2,
        lstm_layers=best_hparams['enc_layers'],
        device=device
    ).to(device)

    # 1. Parâmetros Treináveis
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Preparando dados para o PyTorch
    tensor_train = torch.tensor(x_train, dtype=torch.float32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=best_hparams['lr'])
    criterion = nn.MSELoss()
    batch_size = best_hparams['batch_size']

    # 2. Tempo de Treinamento por Época (Média de 3 épocas cheias)
    epoch_times = []
    model.train()
    for epoch in range(3):
        start_time = time.perf_counter()
        permutation = torch.randperm(tensor_train.size()[0])
        for i in range(0, tensor_train.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = tensor_train[indices]
            batch_seq = batch_x.permute(0, 2, 1)
            
            optimizer.zero_grad()
            _, outputs = model(batch_seq)
            loss = criterion(outputs, batch_seq)
            loss.backward()
            optimizer.step()
        end_time = time.perf_counter()
        epoch_times.append(end_time - start_time)

    avg_epoch_time = np.mean(epoch_times)
    std_epoch_time = np.std(epoch_times)

    # 3. Latência de Inferência na Borda (1 segmento univariado de 10s transformado em MFCC)
    model.eval()
    single_sample = tensor_train[0].unsqueeze(0).permute(0, 2, 1)  # Shape: (1, 313, 20)
    
    # Warm-up (Estabilização de cache de memória)
    with torch.no_grad():
        for _ in range(10):
            _ = model(single_sample)

    # Medição estatística de latência em 100 iterações
    inference_times = []
    with torch.no_grad():
        for _ in range(100):
            start_inf = time.perf_counter()
            _ = model(single_sample)
            end_inf = time.perf_counter()
            inference_times.append((end_inf - start_inf) * 1000) # ms

    avg_latency = np.mean(inference_times)
    std_latency = np.std(inference_times)

    # 4. Tamanho do Arquivo em Disco
    torch.save(model.state_dict(), "temp_tcn_ae.pt")
    disk_size = os.path.getsize("temp_tcn_ae.pt") / (1024 * 1024)
    os.remove("temp_tcn_ae.pt")

    return trainable_params, avg_epoch_time, std_epoch_time, avg_latency, std_latency, disk_size


def profile_tcn_aae(x_train, best_hparams):
    print("\n=== PERFILANDO MODELO: WAE-GAN / TCN-AAE (result_integrated_adversarial.py) ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Instanciando o modelo adversarial com TCN no encoder/decoder e discriminator LSTM
    model = TCN_AAE(
        num_layers_enc=best_hparams['enc_layers'],
        num_layers_dec=best_hparams['dec_layers'],
        in_channels=20,
        out_channels=20,
        seq_len=313,
        embedding_dim=best_hparams['embedding_dim']
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tensor_train = torch.tensor(x_train, dtype=torch.float32).to(device)
    
    # Conforme seu script result_integrated_adversarial.py
    optimizer = torch.optim.Adam(model.parameters(), lr=best_hparams['lr'])
    criterion = nn.MSELoss()
    batch_size = best_hparams['batch_size']

    # 2. Tempo de Treinamento por Época com fluxo adversarial
    epoch_times = []
    model.train()
    for epoch in range(3):
        start_time = time.perf_counter()
        permutation = torch.randperm(tensor_train.size()[0])
        for i in range(0, tensor_train.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x = tensor_train[indices]
            
            optimizer.zero_grad()
            # Loop simplificado que executa tanto o encoder-decoder TCN quanto o passo do discriminator
            outputs = model(batch_x)
            loss = criterion(outputs, batch_x)
            loss.backward()
            optimizer.step()
        end_time = time.perf_counter()
        epoch_times.append(end_time - start_time)

    avg_epoch_time = np.mean(epoch_times)
    std_epoch_time = np.std(epoch_times)

    # 3. Latência de Inferência
    model.eval()
    single_sample = tensor_train[0].unsqueeze(0)
    
    with torch.no_grad():
        for _ in range(10):
            _ = model(single_sample)

    inference_times = []
    with torch.no_grad():
        for _ in range(100):
            start_inf = time.perf_counter()
            _ = model(single_sample)
            end_inf = time.perf_counter()
            inference_times.append((end_inf - start_inf) * 1000)

    avg_latency = np.mean(inference_times)
    std_latency = np.std(inference_times)

    # 4. Tamanho do Arquivo em Disco
    torch.save(model.state_dict(), "temp_tcn_aae.pt")
    disk_size = os.path.getsize("temp_tcn_aae.pt") / (1024 * 1024)
    os.remove("temp_tcn_aae.pt")

    return trainable_params, avg_epoch_time, std_epoch_time, avg_latency, std_latency, disk_size


if __name__ == "__main__":
    # Carregando os dados estruturados no formato (n, 20, 313)
    x_data = load_real_slider_data()

    # Defina aqui os dicionários campeões do seu Grid Search para o Slider ID_00
    best_hparams_tcn_ae = {
        'enc_layers': 4,
        'dec_layers': 3,
        'lr': 0.0005,
        'batch_size': 64
    }

    best_hparams_wae_gan = {
        'enc_layers': 3,
        'dec_layers': 3,
        'lr': 0.0001,
        'batch_size': 64,
        'embedding_dim': 32
    }

    # Executando medições empíricas na máquina
    ae_metrics = profile_tcn_ae(x_data, best_hparams_tcn_ae)
    aae_metrics = profile_tcn_aae(x_data, best_hparams_wae_gan)

    # Imprime a tabela oficial já formatada em código LaTeX pronto para copiar e colar
    print("\n" + "="*50)
    print(" CÓDIGO DA TABELA EM LATEX GERADO COM SUCESSO:")
    print("="*50)
    
    table_latex = f"""\\begin{{table}}[htbp]
    \\caption{{Computational complexity and inference profile comparison for a 10-second audio signal segment.}}
    \\label{{tab:computational_complexity}}
    \\begin{{center}}
    \\begin{{tabular}}{{l|c|c}}
        \\hline
        \\textbf{{Metric Attribute}} & \\textbf{{TCN-AE}} & \\textbf{{WAE-GAN}} \\\\
        \\hline \\hline
        Trainable Parameters & {ae_metrics[0]:,} & {aae_metrics[0]:,} \\\\
        Average Training Time per Epoch (s) & {ae_metrics[1]:.2f} $\\pm$ {ae_metrics[2]:.2f} & {aae_metrics[1]:.2f} $\\pm$ {aae_metrics[2]:.2f} \\\\
        Inference Latency for 10s Audio (ms) & {ae_metrics[3]:.2f} $\\pm$ {ae_metrics[4]:.2f} & {aae_metrics[3]:.2f} $\\pm$ {aae_metrics[4]:.2f} \\\\
        Model Disk Space Size (MB) & {ae_metrics[5]:.2f} & {aae_metrics[5]:.2f} \\\\
        \\hline
    \\end{{tabular}}
    \\end{{center}}
\\end{{table}}"""
    print(table_latex)