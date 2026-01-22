# 导入模块
from typing import Optional, Callable
from torch.nn import functional as F
from collections import OrderedDict
from functools import partial
from torch import Tensor
import torch.nn as nn
import torch
import math
import copy


def _make_divisible(ch, divisor=8, min_ch=None):
    """
    目的：将传入的ch调整为最接近、可被指定除数divisor整除的整数，并确保调整后的值不小于最小通道数min_ch。
    :param ch:输入通道数。
    :param divisor:除数，默认是8。
    :param min_ch:最小通道数。
    :return:返回调整后的通道数。
    """
    # 设置默认最小通道数。若未指定min_ch，则将其设置为divisor。
    if min_ch is None:
        min_ch = divisor
    # 调整通道数。
    new_ch = max(min_ch, int(ch + divisor / 2) // divisor * divisor)
    # 检查调整后的通道数是否过小。如果太小就增加一个divisor。
    if new_ch < 0.9 * ch:
        new_ch += divisor
    return new_ch


# ConvBNActivation类将卷积层、批归一化层和激活函数层组合，形成常用的神经网络模块。
class ConvBNActivation(nn.Sequential):
    def __init__(self,
                 in_planes: int,
                 out_planes: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 groups: int = 1,
                 norm_layer: Optional[Callable[..., nn.Module]] = None,
                 activation_layer: Optional[Callable[..., nn.Module]] = None):
        """
        :param in_planes: 输入通道数。
        :param out_planes:输出通道数。
        :param kernel_size:卷积核大小3*3。
        :param stride:卷积操作步幅为1。
        :param groups:分组卷积的组数为1。
        :param norm_layer:批归一化层的类型，
        :param activation_layer:激活函数层的类型，
        """
        padding = (kernel_size - 1) // 2  # 计算填充的大小。保持输入和输出的空间尺寸一致。
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d  # 设置默认的归一化层为BatchNorm2d。
        if activation_layer is None:
            activation_layer = nn.SiLU  # 设置默认的激活函数层为SiLU。
        # 调用父类方法，卷积层nn.Conv2d，批归一化层norm_layer，激活函数层activation_layer。
        super(ConvBNActivation, self).__init__(nn.Conv2d(
            in_channels=in_planes,
            out_channels=out_planes,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False),
            norm_layer(out_planes),
            activation_layer())


# 实现SE机制，表示能力的注意力机制，通过自适应地重新校准通道间的特征相应。
class SqueezeExcitation(nn.Module):
    def __init__(self, input_c: int, expand_c: int, squeeze_factor: int = 4):
        """
        :param input_c:输入通道数。
        :param expand_c:扩展通道数（块经过操作后的通道数）。
        :param squeeze_factor:压缩因子，用于计算压缩后的通道数，默认为4。
        """
        super(SqueezeExcitation, self).__init__()
        squeeze_c = input_c // squeeze_factor  # 计算压缩后的通道数。
        self.fc1 = nn.Conv2d(expand_c, squeeze_c, 1)  # 定义全连接层fc1。
        self.ac1 = nn.SiLU()  # 定义激活函数为SiLU。
        self.fc2 = nn.Conv2d(squeeze_c, expand_c, 1)  # 定义全连接层fc2。
        self.ac2 = nn.Sigmoid()  # 定义激活函数为Sigmoid。

    def forward(self, x: Tensor) -> Tensor:
        # 进行全局平均池化，将每个通道的空间维度压缩为1，得到形状为(batch_size,channels,1,1)的张量。
        scale = F.adaptive_avg_pool2d(x, output_size=(1, 1))
        # 通道压缩与激活
        scale = self.fc1(scale)
        scale = self.ac1(scale)
        # 通道扩展与激活
        scale = self.fc2(scale)
        scale = self.ac2(scale)
        return scale * x  # 实现通道间的自适应重校准。


# 定义InvertedResidualConfig类，用于定义倒残差块的参数。
class InvertedResidualConfig:
    def __init__(self, kernel: int, input_c: int, out_c: int, expanded_ratio: int, stride: int, use_se: bool,
                 drop_rate: float, index: str, width_coefficient: float):
        """
        :param kernel:卷积核大小，通常为3或5。
        :param input_c:输入通道数。
        :param out_c:输出通道数。
        :param expanded_ratio:扩展比率，用于计算扩展层的通道数。通常为1或6。
        :param stride:卷积操作的步幅。通常是1或2。
        :param use_se:是否使用SE注意力机制（布尔值）。
        :param drop_rate:Dropout比例，用于防止过拟合。
        :param index:块的索引表示，用于区分不同的块。
        :param width_coefficient：宽度系数，用于调整通道数，实现模型的缩放。
        """
        self.input_c = self.adjust_channels(input_c, width_coefficient)
        self.kernel = kernel
        self.expanded_c = self.input_c * expanded_ratio
        self.out_c = self.adjust_channels(out_c, width_coefficient)
        self.use_se = use_se
        self.stride = stride
        self.drop_rate = drop_rate
        self.index = index

    # 使用静态方法调整通道数，使其能够被8整除。（在轻量级网络中，通道数设计为8的倍数，可以更好地利用硬件加速。）
    @staticmethod
    def adjust_channels(channels: int, width_coefficient: float):
        """
        :param channels:原始通道数。
        :param width_coefficient:宽度系数，用于缩放通道数。
        """
        return _make_divisible(channels * width_coefficient, 8)  # 确保结果能够被8整除。


# 定义InvertedResidual类，实现倒残差块。
class InvertedResidual(nn.Module):
    def __init__(self,
                 cnf: InvertedResidualConfig,
                 norm_layer: Callable[..., nn.Module]):
        """
        :param cnf:一个InvertedResidualConfig实例，包含倒残差块的配置参数。
        :param norm_layer:用于指定归一化层的类型。
        """
        super(InvertedResidual, self).__init__()
        # 检测输入步幅是否有误，步幅设定为1或2。
        if cnf.stride not in [1, 2]:
            raise ValueError("illegal stride value")
        # 判断是否需要残差连接。若步幅为1且输入通道数等于输出通道数，则需要残差连接。
        self.use_res_connect = (cnf.stride == 1 and cnf.input_c == cnf.out_c)
        layers = OrderedDict()  # 使用OrderedDict初始化layers，用于存储倒残差块中的各个层。
        activation_layer = nn.SiLU  # 定义激活层为SiLU
        # 扩展层，如果扩展通道数cnf.expanded_c不等于输入通道数cnf.input_c，则添加卷积层进行通道扩展。
        if cnf.expanded_c != cnf.input_c:
            layers.update(
                {"expand_conv": ConvBNActivation(cnf.input_c, cnf.expanded_c, kernel_size=1, norm_layer=norm_layer,
                                                 activation_layer=activation_layer)})
        # 深度可分离卷积层，卷积核大小为cnf.kernel，步幅为cnf.stride，组数为cnf.expanded_c（即每个输入通道独立进行卷积）。
        layers.update({"dwconv": ConvBNActivation(cnf.expanded_c, cnf.expanded_c, kernel_size=cnf.kernel,
                                                  stride=cnf.stride, groups=cnf.expanded_c, norm_layer=norm_layer,
                                                  activation_layer=activation_layer)})
        # SE机制，若cnf.use_se为True则添加一个SE块，用于自适应地重新校准通道间的特征响应。
        if cnf.use_se:
            layers.update({"se": SqueezeExcitation(cnf.input_c, cnf.expanded_c)})
        # 投影层：添加一个1*1卷积层，将通道数从扩展通道数cnf.expanded_c减少到输出通道数cnf.out_c。
        layers.update({"project_conv": ConvBNActivation(cnf.expanded_c, cnf.out_c, kernel_size=1, norm_layer=norm_layer,
                                                        activation_layer=nn.Identity)})  # 使用nn.Identity表示不做任何激活操作。
        self.block = nn.Sequential(layers)  # 构建块，使用nn.Sequential将所有层组合成一个有序的容器。
        self.out_channels = cnf.out_c  # 输出通道数
        self.is_stride = cnf.stride > 1  # 如果步幅大于1，则为True，表示块会改变特征图的尺寸。
        # 若cnf.drop_rate大于0，则添加Dropout层；否则不进行Dropout操作。
        if cnf.drop_rate > 0:
            self.dropout = nn.Dropout2d(p=cnf.drop_rate, inplace=True)
        else:
            self.dropout = nn.Identity()

    # 定义前向传播方法，x为输入张量。
    def forward(self, x: Tensor) -> Tensor:
        result = self.block(x)  # 将输入张量x通过self.block。
        result = self.dropout(result)  # 将中间结果通过self.dropout层，进行Dropout操作。
        # 如果需要进行残差连接，则将输入张量x加入到中间结果。
        if self.use_res_connect:
            result += x
        return result  # 返回最终的结果张量。


# 定义EfficientNet类，通过复合缩放方法来实现更好的性能。
class EfficientNet(nn.Module):
    def __init__(self,
                 width_coefficient: float,
                 depth_coefficient: float,
                 num_classes: int = 206,
                 dropout_rate: float = 0.2,
                 drop_connect_rate: float = 0.2,
                 block: Optional[Callable[..., nn.Module]] = None,
                 norm_layer: Optional[Callable[..., nn.Module]] = None
                 ):
        """
        :param width_coefficient:宽度系数，用于缩放网络的通道数。
        :param depth_coefficient:深度系数，用于缩放网络的深度。
        :param num_classes:分类任务的类别数，默认是206。
        :param dropout_rate:Dropout比例，用于防止过拟合。
        :param drop_connect_rate:Drop Connect比例，用于随机丢弃路径。
        :param block:用于构建倒残差块的类，默认为InvertedResidual。
        :param norm_layer:归一化层的类型，默认为nn.BatchNorm2d。
        """
        super(EfficientNet, self).__init__()
        # 定义了EfficientNet的基本结构，包括每个阶段的卷积核大小、输入通道数、输出通道数、扩展比率、步幅、是否使用SE机制、Drop Connect比例和重复次数。
        default_cnf = [[3, 32, 16, 1, 1, True, drop_connect_rate, 1],
                       [3, 16, 24, 6, 2, True, drop_connect_rate, 2],
                       [5, 24, 40, 6, 2, True, drop_connect_rate, 2],
                       [3, 40, 80, 6, 2, True, drop_connect_rate, 3],
                       [5, 80, 112, 6, 1, True, drop_connect_rate, 3],
                       [5, 112, 192, 6, 2, True, drop_connect_rate, 4],
                       [3, 192, 320, 6, 1, True, drop_connect_rate, 1]]

        # 辅助函数：根据深度系数计算每个阶段的重复次数，并向上取整。
        def round_repeats(repeats):
            return int(math.ceil(depth_coefficient * repeats))

        # 如果未指定block，则使用InvertedResidual。
        if block is None:
            block = InvertedResidual
        # 如果未指定norm_layer，则使用nn.BatchNorm2d,并设置eps=1e-3和momentum=0.1。
        if norm_layer is None:
            norm_layer = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.1)
        # 通道调整：使用InvertedResidualConfig.adjust_channels根据宽度系数调整通道数。
        adjust_channels = partial(InvertedResidualConfig.adjust_channels, width_coefficient=width_coefficient)
        # 固定函数的部分参数，并返回一个新的函数。
        bneck_conf = partial(InvertedResidualConfig, width_coefficient=width_coefficient)
        # 初始化变量
        b = 0  # 初始化计数器b，用于跟踪当前块的索引。
        num_blocks = float(sum(round_repeats(i[-1]) for i in default_cnf))  # 计算所有阶段的总块数
        inverted_residual_setting = []  # 初始化空列表，用于存储所有倒残差块的配置。
        # 遍历默认配置，stage是阶段的索引，args是该阶段的具体配置列表。
        for stage, args in enumerate(default_cnf):
            # 复制配置并计算重复次数。
            cnf = copy.copy(args)  # 创建当前阶段配置的副本，避免修改原始配置。
            # 根据深度系数计算实际的重复次数，并遍历每个重复块。
            for i in range(round_repeats(cnf.pop(-1))):
                # 对于每个阶段的第一个块，保持原始配置；对于后续的块，更新配置。
                if i > 0:
                    cnf[-3] = 1  # 步幅设置为1，同一阶段的后续块不改变特征图的尺寸。
                    cnf[1] = cnf[2]  # 将输入通道数设置为与输出通道数相同，以保持残差连接的通道数一致。
                cnf[-1] = args[-2] * b / num_blocks  # 更新Dropout比例
                # 生成块索引并添加到配置列表。
                index = str(stage + 1) + chr(i + 97)  # 生成块的索引，格式为1a，2a，2b等。
                inverted_residual_setting.append(bneck_conf(*cnf, index))  # 使用bneck_conf创建配置实例，并将其添加到列表中。
                b += 1  # 递增计数器b。
        # 构建EfficientNet模型的层结构。
        layers = OrderedDict()  # 存储模型的各个层。
        # 添加第一个卷积层：输入通道数为3；输出通道数根据宽度系数调整；卷积核大小为3*3；步幅为2，用于下采样特征图。
        layers.update({"stem_conv": ConvBNActivation(in_planes=3, out_planes=adjust_channels(32), kernel_size=3,
                                                     stride=2, norm_layer=norm_layer)})
        # 构建倒残差块
        for cnf in inverted_residual_setting: layers.update({cnf.index: block(cnf, norm_layer)})
        # 添加顶部卷积层
        last_conv_input_c = inverted_residual_setting[-1].out_c  # 最后一个倒残差块的输出通道数。
        last_conv_output_c = adjust_channels(1280)  # 顶部卷积层的输出通道数，固定为1280，并根据宽度系数调整。
        layers.update({"top": ConvBNActivation(in_planes=last_conv_input_c, out_planes=last_conv_output_c,
                                               kernel_size=1, norm_layer=norm_layer)})
        self.features = nn.Sequential(layers)  # 构建特征提取部分
        self.avgpool = nn.AdaptiveAvgPool2d(1)  # 构建全局平均池化层
        classifier = []  # 存储分类器的层
        # 如果dropout_rate大于0，则添加Dropout层，用于防止过拟合。
        if dropout_rate > 0: classifier.append(nn.Dropout(p=dropout_rate, inplace=True))
        classifier.append(nn.Linear(last_conv_output_c, num_classes))  # 将特征向量从1280last_conv_output_c映射到num_classes。
        self.classifier = nn.Sequential(*classifier)  # 将classifier列表中的层组合成一个模块。
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")  # 使用Kaiming正态分布初始化权重，偏置初始化为0。
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):  # 权重初始化为1，偏置初始化为0。
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):  # 权重使用正态分布初始化，偏置初始化为0.
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    # 定义前向传播方法_forward_impl，输入张量x。
    def _forward_impl(self, x: Tensor) -> Tensor:
        x = self.features(x)  # 将输入张量x通过特征提取，得到特征图。
        x = self.avgpool(x)  # 对特征图进行全局平均池化，得到固定大小的特征向量。
        x = torch.flatten(x, 1)  # 将特征向量展平为一维。
        x = self.classifier(x)  # 将展平的特征向量通过分类器，得到最终的分类结果。
        return x

    # 定义前向传播方法forward。
    def forward(self, x: Tensor) -> Tensor:
        return self._forward_impl(x)


def efficientnet_b0(num_classes=206):
    """
    定义了EfficientNetB0函数，用于创建和配置一个EfficientNet-B0模型。设定分类任务的类别数是206.
    输入图像的大小为224*224。
    宽度系数width_coefficient为1.0；
    深度系数depth_coefficient为1.0；
    Dropout比例dropout_rate（整体网络中最后一层全连接层的随机失活比率）为0.2。
    """
    return EfficientNet(width_coefficient=1.0, depth_coefficient=1.0, dropout_rate=0.2, num_classes=num_classes)