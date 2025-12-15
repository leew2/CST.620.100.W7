import torch
import torch.nn as nn
import torch.optim as optims

def train(model, dataset, epochs = 50):
    # cuda user. does nothing if not on cuda
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device=device)
    dataset = dataset.to(device=device)
    
    crit = nn.MSELoss()
    optim = optims.Adam(model.parameters(), lr=0.001)

    sample = 1000
    train_datas = torch.rand(sample, 3) * 2 - 1
    train_labels = torch.rand(sample, 4)

    for epoch in range(epochs):
        optim.zero_grad()
        output = model(train_datas)
        loss = crit(output, train_labels)
        loss.backward()
        optim.step()
        if epoch % 10 == 0:
            print(f'Epoch {epoch}/{epochs} --- Loss: {loss.item():.4f}')


    # release
    if torch.cuda.is_available():
        model = model.cpu()
        dataset = dataset.cpu()
        torch.cuda.empty_cache() # in case there is any leftover

    return model

