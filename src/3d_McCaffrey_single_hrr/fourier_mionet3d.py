"""3D Fourier-MIONet used at every level of the nested Fourier-MIONet (Section 3.3, Table E.7)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from deepxde.nn.nn import NN
from deepxde.nn import activations
from deepxde.data.data import Data
from deepxde.data.sampler import BatchSampler
from deepxde.nn.pytorch.fnn import FNN

# width -> (modes1, modes2, modes3, n_blocks) (Table F.8)
CONFIGS = {16: (4, 4, 4, 1), 24: (8, 8, 4, 2), 32: (8, 8, 8, 2), 48: (12, 12, 8, 3)}


class QuadrupleCartesianProd(Data):
    """Cartesian product data format for MIONet: X = (branch1, branch2, trunk), y of shape (N, n_trunk*n_points)."""

    def __init__(self, X_train, y_train, X_test, y_test):
        self.train_x, self.train_y = X_train, y_train
        self.test_x, self.test_y = X_test, y_test
        self.branch_sampler = BatchSampler(len(X_train[0]), shuffle=True)
        self.trunk_sampler = BatchSampler(len(X_train[2]), shuffle=True)

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return loss_fn(targets, outputs)

    def train_next_batch(self, batch_size=None):
        if batch_size is None:
            return self.train_x, self.train_y
        if not isinstance(batch_size, (tuple, list)):
            indices = self.branch_sampler.get_next(batch_size)
            return (self.train_x[0][indices], self.train_x[1][indices], self.train_x[2]), self.train_y[indices]
        indices_branch = self.branch_sampler.get_next(batch_size[0])
        indices_trunk = self.trunk_sampler.get_next(batch_size[1])
        return (
            self.train_x[0][indices_branch],
            self.train_x[1][indices_branch],
            self.train_x[2][indices_trunk],
        ), self.train_y[indices_branch, :][:, indices_trunk]

    def test(self):
        return self.test_x, self.test_y


class MIONetCartesianProd(NN):
    """MIONet with two branch nets and a Fourier decoder."""

    def __init__(
        self,
        layer_sizes_branch1,
        layer_sizes_branch2,
        layer_sizes_trunk,
        activation_trunk,
        kernel_initializer,
        merge_operation="mul",
        layer_sizes_output_merger=None,
    ):
        super().__init__()
        self.activation_trunk = activations.get(activation_trunk)
        self.branch1 = layer_sizes_branch1[1]
        self.branch2 = layer_sizes_branch2[1]
        self.output_merger = layer_sizes_output_merger[1]
        self.trunk = FNN(layer_sizes_trunk, self.activation_trunk, kernel_initializer)
        self.merge_operation = merge_operation

    def forward(self, inputs):
        x_func1, x_func2, x_loc = inputs[0], inputs[1], inputs[2]
        # Branch nets: (batch, width, nx, ny, nz)
        y_func1 = self.branch1(x_func1)
        y_func2 = self.branch2(x_func2)
        if self.merge_operation == "sum":
            y_func = y_func1 + y_func2
        elif self.merge_operation == "mul":
            y_func = torch.mul(y_func1, y_func2)
        else:
            raise NotImplementedError(f"{self.merge_operation} operation to be implimented")
        # Trunk net: (n_directions, width)
        y_loc = self.activation_trunk(self.trunk(x_loc))
        # (batch, n_directions, width, nx, ny, nz) -> Fourier decoder
        y_func = y_func[:, None, :, :, :, :]
        y_loc = y_loc[None, :, :, None, None, None]
        y = torch.mul(y_func, y_loc)
        batch_size, s_size, channal_num, x_size, y_size, z_size = y.shape
        y = y.reshape(batch_size * s_size, channal_num, x_size, y_size, z_size)
        y = self.output_merger(y)
        y = y.reshape(batch_size, s_size * x_size * y_size * z_size)
        if self._output_transform is not None:
            y = self._output_transform(inputs, y)
        return y


class SpectralConv3d(nn.Module):
    """3D Fourier layer: FFT, linear transform, inverse FFT."""

    def __init__(self, in_channels, out_channels, modes1, modes2, modes3):
        super(SpectralConv3d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, self.modes3, dtype=torch.cfloat))

    def compl_mul3d(self, input, weights):
        return torch.einsum("bixyz,ioxyz->boxyz", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        x_ft = torch.fft.rfftn(x, dim=[-3, -2, -1])
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-3), x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, :self.modes2, :self.modes3], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, :self.modes2, :self.modes3], self.weights2)
        out_ft[:, :, :self.modes1, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, :self.modes1, -self.modes2:, :self.modes3], self.weights3)
        out_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3] = \
            self.compl_mul3d(x_ft[:, :, -self.modes1:, -self.modes2:, :self.modes3], self.weights4)
        return torch.fft.irfftn(out_ft, s=(x.size(-3), x.size(-2), x.size(-1)))


class decoder(nn.Module):
    """Fourier decoder: num_blocks Fourier layers followed by a two-layer pointwise projection."""

    def __init__(self, modes1, modes2, modes3, width, num_blocks=4):
        super(decoder, self).__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.width = width
        self.width2 = width * 4
        self.convs = nn.ModuleList([SpectralConv3d(self.width, self.width, modes1, modes2, modes3) for _ in range(num_blocks)])
        self.ws = nn.ModuleList([nn.Conv1d(self.width, self.width, 1) for _ in range(num_blocks)])
        self.fc1 = nn.Linear(self.width, self.width2)
        self.fc2 = nn.Linear(self.width2, 1)

    def forward(self, x):
        batchsize = x.shape[0]
        size_x, size_y, size_z = x.shape[2], x.shape[3], x.shape[4]
        for conv, w in zip(self.convs, self.ws):
            x1 = conv(x)
            x2 = w(x.view(batchsize, self.width, -1)).view(batchsize, self.width, size_x, size_y, size_z)
            x = F.relu(x1 + x2)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x.squeeze()


class branch_withx(nn.Module):
    """Level 4 branch: (x, y, z, kappa) or (x, y, z, T) -> width channels."""

    def __init__(self, width):
        super(branch_withx, self).__init__()
        self.width = width
        self.fc0 = nn.Linear(4, self.width)

    def forward(self, x):
        x = self.fc0(x)
        return x.permute(0, 4, 1, 2, 3)


class branch1_withx(nn.Module):
    """Levels 3-1, second branch: (x, y, z, kappa, T) -> width channels."""

    def __init__(self, width):
        super(branch1_withx, self).__init__()
        self.width = width
        self.fc0 = nn.Linear(5, self.width)

    def forward(self, x):
        x = self.fc0(x)
        return x.permute(0, 4, 1, 2, 3)


class branchDeconv3_withx(nn.Module):
    """Level 3, first branch: coarse (x, y, z, I_1..I_16) on 30x30x30 -> 24x24x40."""

    def __init__(self, width):
        super(branchDeconv3_withx, self).__init__()
        self.width = width
        self.dim = 19
        self.fc0 = nn.Linear(self.dim, self.width)
        self.conv1 = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=5)
        self.conv2 = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=5)
        self.deconv = nn.ConvTranspose3d(in_channels=self.dim, out_channels=self.dim, kernel_size=(5, 5, 2), stride=(1, 1, 2), padding=(1, 1, 2))

    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.deconv(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc0(x)
        return x.permute(0, 4, 1, 2, 3)


class branchDeconv2_withx(nn.Module):
    """Level 2, first branch: coarse (x, y, z, I_1..I_16) on 24x24x40 -> 40x40x40."""

    def __init__(self, width):
        super(branchDeconv2_withx, self).__init__()
        self.width = width
        self.fc0 = nn.Linear(19, self.width)
        self.deconv1 = nn.ConvTranspose3d(in_channels=19, out_channels=19, kernel_size=(10, 10, 1))
        self.deconv2 = nn.ConvTranspose3d(in_channels=19, out_channels=19, kernel_size=(8, 8, 1))

    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc0(x)
        return x.permute(0, 4, 1, 2, 3)


class branchDeconv1_withx(nn.Module):
    """Level 1, first branch: coarse (x, y, z, I_1..I_16) on 40x40x40 -> 48x48x80."""

    def __init__(self, width):
        super(branchDeconv1_withx, self).__init__()
        self.width = width
        self.fc0 = nn.Linear(19, self.width)
        self.deconv1 = nn.ConvTranspose3d(in_channels=19, out_channels=19, kernel_size=(5, 5, 4), stride=(1, 1, 2), padding=(0, 0, 1))
        self.deconv2 = nn.ConvTranspose3d(in_channels=19, out_channels=19, kernel_size=(5, 5, 3), stride=(1, 1, 1), padding=(0, 0, 1))

    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = x.permute(0, 2, 3, 4, 1)
        x = self.fc0(x)
        return x.permute(0, 4, 1, 2, 3)


def fourier_mionet_3d(level, n, modes1, modes2, modes3, nblocks, activation="swish"):
    """Fourier-MIONet of one level ("four" coarsest ... "one" finest); `activation` is the trunk activation."""
    activation = {"gelu": torch.nn.GELU(), "swish": torch.nn.SiLU()}.get(activation, activation)

    if level == "four":
        merge_operation = "sum"
        branchnet1, branchnet2 = branch_withx, branch_withx
    else:
        merge_operation = "mul"
        branchnet1 = {"three": branchDeconv3_withx, "two": branchDeconv2_withx, "one": branchDeconv1_withx}[level]
        branchnet2 = branch1_withx

    net = MIONetCartesianProd(
        [None, branchnet1(n)],
        [None, branchnet2(n)],
        [2, n, n, n],
        activation,
        "Glorot normal",
        merge_operation=merge_operation,
        layer_sizes_output_merger=[n, decoder(modes1, modes2, modes3, n, nblocks)],
    )

    def output_transform(inputs, outputs):
        return outputs**2

    net.apply_output_transform(output_transform)
    return net
