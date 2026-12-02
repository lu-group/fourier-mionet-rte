import torch
import torch.nn as nn
import torch.nn.functional as F
import deepxde as dde
from deepxde.nn.nn import NN
from deepxde.nn import activations
from deepxde.nn.pytorch.fnn import FNN
from utils import count_model_params, QuadrupleCartesianProd


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        """2D Fourier layer. It does FFT, linear transform, and Inverse FFT."""
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):

        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]

        x_ft = torch.fft.rfftn(x, dim=[-2,-1])

        out_ft = torch.zeros(batchsize, self.out_channels,x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)

        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, -self.modes2:], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, -self.modes2:], self.weights4)

        x = torch.fft.irfftn(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class decoder(nn.Module):
    def __init__(self, modes1, modes2, width,width2):
        super(decoder, self).__init__()

        self.modes1 = modes1
        self.modes2 = modes2
        self.width = width
        
        self.conv0 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv1 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv2 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)
        self.conv3 = SpectralConv2d(self.width, self.width, self.modes1, self.modes2)

        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)
        self.w3 = nn.Conv1d(self.width, self.width, 1)

        self.fc1 = nn.Linear(self.width, width2)
        self.fc2 = nn.Linear(width2, 1)

    def forward(self, x):
        batchsize = x.shape[0]
        size_x, size_y =  x.shape[2], x.shape[3]
        
        x1 = self.conv0(x)
        x2 = self.w0(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2 
        x = F.relu(x)
        
        x1 = self.conv1(x)
        x2 = self.w1(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2 
        x = F.relu(x)
        
        x1 = self.conv2(x)
        x2 = self.w2(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2 
        x = F.relu(x)
        
        x1 = self.conv3(x)
        x2 = self.w3(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y)
        x = x1 + x2
        x = F.relu(x)

        x = x.permute(0, 2, 3, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        
        x = x.view(batchsize, size_x, size_y, 1)
        
        return x.squeeze()

class branch(nn.Module):
    def __init__(self,width):
        super(branch, self).__init__()
        self.width = width
        self.fc0 = nn.Linear(1, self.width)

    def forward(self, x):
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)
        return x

class MIONetCartesianProd(NN):
    """MIONet with two input functions; the summed branch features are multiplied by the trunk
    features of every direction and decoded by a Fourier decoder."""

    def __init__(self, branch1, branch2, layer_sizes_trunk, activation_trunk, kernel_initializer, output_merger):
        super().__init__()
        self.branch1 = branch1
        self.branch2 = branch2
        self.activation_trunk = activations.get(activation_trunk)
        self.trunk = FNN(layer_sizes_trunk, self.activation_trunk, kernel_initializer)
        self.output_merger = output_merger

    def forward(self, inputs):
        x_func1, x_func2, x_loc = inputs[0], inputs[1], inputs[2]
        # Branch nets encode the input functions: (batch, width, nx, ny)
        y_func = self.branch1(x_func1) + self.branch2(x_func2)
        # Trunk net encodes the directions: (n_directions, width)
        y_loc = self.activation_trunk(self.trunk(x_loc))
        # (batch, n_directions, width, nx, ny) -> Fourier decoder
        y = torch.mul(y_func[:, None, :, :, :], y_loc[None, :, :, None, None])
        batch_size, s_size, channel_num, x_size, y_size = y.shape
        y = y.reshape(batch_size * s_size, channel_num, x_size, y_size)
        y = self.output_merger(y)
        y = y.reshape(batch_size, s_size * x_size * y_size)
        if self._output_transform is not None:
            y = self._output_transform(inputs, y)
        return y


def deeponet_2d_fourier(X_train, I_train, X_test, I_test,
                     isRestore=False,
                     model_restore_path = "./model/model2d_pool_fourier_32-300000.pt",
                     model_save_path = "./model/model2d_pool_fourier_32",
                     output_dir = "./logs/history",
                     activation = "swish",
                     batch_b = 4,
                     n = 32,
                     iterations = 300000,
                     optimizer ="adam"):
    dim_x = X_train[-1].shape[-1]
    activation = {"gelu": torch.nn.GELU(), "swish": torch.nn.SiLU()}.get(activation, activation)

    data = QuadrupleCartesianProd(X_train, I_train, X_test, I_test)
    print(data.train_x[0].shape, data.train_x[1].shape, data.train_x[-1].shape, data.train_y.shape, data.test_y.shape)

    net = MIONetCartesianProd(branch(n), branch(n), [dim_x, n, n, n, n], activation, "Glorot normal", decoder(8, 8, n, n))
    print("# Parameters (deepxde, real):", count_model_params(net))

    def output_transform(inputs, outputs):
        return outputs**2

    net.apply_output_transform(output_transform)

    if optimizer=="adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    model2d = dde.Model(data, net)
    model2d.compile(optimizer, decay=("inverse time", iterations // 100, 1e-3), metrics=["l2 relative error"])
    if isRestore:
        model2d.restore(model_restore_path)
        print("Model restored from: ", model_restore_path)
    else:
        print("Batch size of branch:", batch_b, ", Optimizer:", optimizer, ", #Iterations:", iterations)
        losshistory, train_state = model2d.train(iterations=iterations, batch_size=batch_b, display_every=500, model_save_path=model_save_path)
        dde.utils.save_loss_history(losshistory, f"{output_dir}/loss.dat")
    return model2d
