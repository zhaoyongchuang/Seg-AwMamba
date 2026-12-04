from utils.paths import data_path
import itertools
import random


import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from skimage import transform as sk_trans
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
import h5py
import torchvision.transforms
from torch.utils.data import Dataset
from torchvision import transforms



class Normalise(object):
    def __call__(self, sample):
        image = sample['image']
        return{'image': (image - image.min()) / (image.max()-image.min()), 'label': sample['label']}

class BaseDataSets(Dataset):
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.sample_list = []
        self.split = split
        self.transform = transform
        if self.split == 'train':
            with open(self._base_dir + '/train_slices.list', 'r') as f1:
                self.sample_list = f1.readlines()
            self.sample_list = [item.replace('\n', '') for item in self.sample_list]

        elif self.split == 'val':
            with open(self._base_dir + '/val.list', 'r') as f:
                self.sample_list = f.readlines()
            self.sample_list = [item.replace('\n', '') for item in self.sample_list]
        if num is not None and self.split == "train":
            self.sample_list = self.sample_list[:num]
        print("total {} samples".format(len(self.sample_list)))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        case = self.sample_list[idx]
        if self.split == "train":
            h5f = h5py.File(self._base_dir + "/data/slices/{}.h5".format(case), 'r')
        else:
            h5f = h5py.File(self._base_dir + "/data/{}.h5".format(case), 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.split == "train":
            sample = self.transform(sample)
        sample["idx"] = idx
        return sample


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # ind = random.randrange(0, img.shape[0])
        # image = img[ind, ...]
        # label = lab[ind, ...]
        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))
        sample = {'image': image, 'label': label}
        return sample


class LAHeart(Dataset):
    """ LA Dataset """

    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.list'
        test_path = self._base_dir + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/2018LA_Seg_Training Set/" + image_name + "/mri_norm2.h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)

        return sample


class Pancreas(Dataset):
    """ Pancreas Dataset """

    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = data_path('Pancreas') + '/train.list'
        test_path = data_path('Pancreas') + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        #print(image_name)
        h5f = h5py.File(data_path('Pancreas') + "/Pancreas_h5/" + image_name + "_norm.h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample



class Knee(Dataset):
    """ Knee Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = data_path('Knee/')
        self.transform = transform
        self.sample_list = []
# ../data/Knee/train.txt
        train_path = data_path('Knee/train.txt')
        test_path = data_path('Knee/test.txt')

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(data_path('Knee/cropped_h5/') + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)

        return sample






class Hippocampus(Dataset):
    """ Hippocampus Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = data_path('Hippocampus/') + 'train.txt'
        test_path = data_path('Hippocampus/') + 'test.txt'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(data_path('Hippocampus/Hippocampus_h5/')+"hippocampus_"   + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)

        return sample




class BraTS(Dataset):
    """ BraTS Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.txt'
        test_path = self._base_dir + '/test.txt'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/BraTS2019_h5/" + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)

        return sample





class BraTS2021(Dataset):
    """ BraTS2021 Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.txt'
        test_path = self._base_dir + '/test.txt'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/h5/" + image_name, 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class Prostate(Dataset):
    """ Task05_Prostate Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.list'
        test_path = self._base_dir + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/Prostate_h5/" + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class Spleen(Dataset):
    """ Task09_Spleen Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.list'
        test_path = self._base_dir + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/Spleen_h5/" + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class LA_cavity_h5(Dataset):
    """ CARE Left Atrium task2 Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.txt'
        test_path = self._base_dir + '/test.txt'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/train_data/" + image_name + "/mri_norm2.h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample


class Resize(object):

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        (w, h, d) = image.shape
        label = label.astype(np.bool)
        image = sk_trans.resize(image, self.output_size, order=1, mode='constant', cval=0)
        label = sk_trans.resize(label, self.output_size, order=0)
        assert (np.max(label) == 1 and np.min(label) == 0)
        assert (np.unique(label).shape[0] == 2)

        return {'image': image, 'label': label}


class CenterCrop(object): # CenterCrop是一个用于中心裁剪的类
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        # pad the sample if necessary
        if label.shape[0] <= self.output_size[0] or label.shape[1] <= self.output_size[1] or label.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - label.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image.shape

        w1 = int(round((w - self.output_size[0]) / 2.))
        h1 = int(round((h - self.output_size[1]) / 2.))
        d1 = int(round((d - self.output_size[2]) / 2.))

        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]

        return {'image': image, 'label': label}


class RandomCrop(object): # RandomCrop是一个用于随机裁剪的类
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size, with_sdf=False):
        self.output_size = output_size
        self.with_sdf = with_sdf

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        if self.with_sdf:
            sdf = sample['sdf']

        # pad the sample if necessary
        if label.shape[0] <= self.output_size[0] or label.shape[1] <= self.output_size[1] or label.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - label.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            if self.with_sdf:
                sdf = np.pad(sdf, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image.shape

        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = np.random.randint(0, d - self.output_size[2])

        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        if self.with_sdf:
            sdf = sdf[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            return {'image': image, 'label': label, 'sdf': sdf}
        else:
            return {'image': image, 'label': label}


class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image, label = random_rot_flip(image, label)

        return {'image': image, 'label': label}


class RandomRot(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        image, label = random_rotate(image, label)

        return {'image': image, 'label': label}


class RandomNoise(object):
    def __init__(self, mu=0, sigma=0.1):
        self.mu = mu
        self.sigma = sigma

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        noise = np.clip(self.sigma * np.random.randn(image.shape[0], image.shape[1], image.shape[2]), -2 * self.sigma,
                        2 * self.sigma)
        noise = noise + self.mu
        image = image + noise
        return {'image': image, 'label': label}


# class RandomPerturbation(object): # 用于随机扰动
#     def __init__(self, mu=0, sigma=0.1):
#         self.mu = mu
#         self.sigma = sigma

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         xi = 1e-6
#         d = torch.Tensor(image.size()).normal_()
#         d = xi * torch.nn.functional.normalize(d, p=2, dim=1)
#         # d = Variable(d, requires_grad=True)
#         d = d.cuda()
#         image = image + d
#         return {'image': image, 'label': label}


class RandomPerturbation(object):
    def __init__(self, mu=0, sigma=0.1):
        self.mu = mu
        self.sigma = sigma

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        xi = 1e-6

        # 确保 image 是一个 NumPy 数组或 PyTorch 张量
        if isinstance(image, np.ndarray):
            image_shape = image.shape
        elif torch.is_tensor(image):
            image_shape = image.size()
        else:
            raise TypeError("Image must be a NumPy array or PyTorch tensor")

        # 生成随机扰动
        d = torch.randn(image_shape)
        d = xi * torch.nn.functional.normalize(d, p=2, dim=0)

        # 将扰动添加到图像中
        image = image + d.numpy() if isinstance(image, np.ndarray) else image + d

        return {'image': image, 'label': label}
class CreateOnehotLabel(object):
    def __init__(self, num_classes):
        self.num_classes = num_classes

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        onehot_label = np.zeros((self.num_classes, label.shape[0], label.shape[1], label.shape[2]), dtype=np.float32)
        for i in range(self.num_classes):
            onehot_label[i, :, :, :] = (label == i).astype(np.float32)
        return {'image': image, 'label': label, 'onehot_label': onehot_label}


# class ToTensor(object):
#     """Convert ndarrays in sample to Tensors."""

#     def __call__(self, sample):
#         image = sample['image']
#         image = image.reshape(1, image.shape[0], image.shape[1], image.shape[2]).astype(np.float32)
#         if 'onehot_label' in sample:
#             return {'image': torch.from_numpy(image), 'label': torch.from_numpy(sample['label']).long(),
#                     'onehot_label': torch.from_numpy(sample['onehot_label']).long()}
#         else:
#             return {'image': torch.from_numpy(image), 'label': torch.from_numpy(sample['label']).long()}

import numpy as np
import torch

class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        image = sample['image']
        image = image.reshape(1, image.shape[0], image.shape[1], image.shape[2]).astype(np.float32)
        label = np.array(sample['label']).astype(np.int64)
        if 'onehot_label' in sample:
            onehot_label = np.array(sample['onehot_label']).astype(np.int64)
            return {'image': torch.from_numpy(image), 'label': torch.from_numpy(label),
                    'onehot_label': torch.from_numpy(onehot_label)}
        else:
            return {'image': torch.from_numpy(image), 'label': torch.from_numpy(label)}



class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices
    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    """

    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices # 有标签数据的索引
        self.secondary_indices = secondary_indices # 无标签数据的索引
        self.secondary_batch_size = secondary_batch_size # 无标签数据的batch_size
        self.primary_batch_size = batch_size - secondary_batch_size # 有标签数据的batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices) #
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch)
            in zip(grouper(primary_iter, self.primary_batch_size),
                   grouper(secondary_iter, self.secondary_batch_size))
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable): # 用来迭代有标签数据的索引
    return np.random.permutation(iterable) # 随机打乱


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)


# import torch
# import numpy
# import random
# import cv2
# from PIL import ImageEnhance, ImageFilter, Image
# from scipy.ndimage.interpolation import zoom
# from scipy import ndimage

# transform_type_dict = dict(
#     brightness=ImageEnhance.Brightness, contrast=ImageEnhance.Contrast,
#     sharpness=ImageEnhance.Sharpness,   color=ImageEnhance.Color
# )


# class RandomColorJitter(object):
#     def __init__(self, transform_dict):
#         self.transforms = [(transform_type_dict[k], transform_dict[k]) for k in transform_dict]

#     def __call__(self, sample):
#         img = sample['image']
#         out = Image.fromarray((img * 255).astype(numpy.uint8))
#         rand_num = numpy.random.uniform(0, 1, len(self.transforms))
#         for i, (transformer, alpha) in enumerate(self.transforms):
#             r = alpha * (rand_num[i]*2.0 - 1.0) + 1   # r in [1-alpha, 1+alpha)
#             out = transformer(out).enhance(r)
#         out = numpy.array(out).astype(float) / 255.0
#         sample.update({'image': out})
#         return sample


# class RandomBrightness(object):
#     def __init__(self, region):
#         self.region = region

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         scale = random.uniform(self.region[0], self.region[1])
#         image = image * scale
#         image = numpy.clip(image, a_min=0., a_max=1.)
#         sample = {'image': image, 'label': label}
#         return sample


# class RandomZoom(object):
#     def __init__(self, region):
#         self.region = region

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         self.output_size = image.shape
#         scale = random.uniform(self.region[0], self.region[1])
#         w_, h_ = int(image.shape[0] * scale), int(image.shape[1] * scale)
#         image = cv2.resize(image, dsize=(h_, w_), interpolation=cv2.INTER_CUBIC)
#         label = cv2.resize(label, dsize=(h_, w_), interpolation=cv2.INTER_NEAREST)
#         sample = {'image': image, 'label': label}
#         return sample


# class RandomGenerator(object):
#     def __init__(self, output_size):
#         self.output_size = output_size

#     @ staticmethod
#     def random_rot_flip(image, label):
#         k = numpy.random.randint(0, 4)
#         image = numpy.rot90(image, k)
#         label = numpy.rot90(label, k)
#         axis = numpy.random.randint(0, 2)
#         image = numpy.flip(image, axis=axis).copy()
#         label = numpy.flip(label, axis=axis).copy()
#         return image, label

#     @ staticmethod
#     def random_rotate(image, label):
#         angle = numpy.random.randint(-20, 20)
#         image = ndimage.rotate(image, angle, order=0, reshape=False)
#         label = ndimage.rotate(label, angle, order=0, reshape=False)
#         return image, label

#     @ staticmethod
#     def blur(img, p=0.5):
#         img = Image.fromarray((img * 255).astype(numpy.uint8))
#         if random.random() < p:
#             sigma = numpy.random.uniform(0.1, 2.0)
#             img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
#         img = numpy.array(img).astype(float) / 255.0
#         return img

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         # ind = random.randrange(0, img.shape[0])
#         # image = img[ind, ...]
#         # label = lab[ind, ...]
#         if random.random() > 0.5:
#             image, label = self.random_rot_flip(image, label)
#         elif random.random() < 0.5:
#             image, label = self.random_rotate(image, label)

#         image = self.blur(image)
#         image = image.astype(numpy.float32)
#         label = label.astype(numpy.uint8)
#         return {'image': image, 'label': label}



# class RandomRotFlip(object):
#     """
#     Crop randomly flip the dataset in a sample
#     Args:
#     output_size (int): Desired output size
#     """

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         k = numpy.random.randint(0, 4)
#         image = numpy.rot90(image, k)
#         label = numpy.rot90(label, k)
#         axis = numpy.random.randint(0, 2)
#         image = numpy.flip(image, axis=axis).copy()
#         label = numpy.flip(label, axis=axis).copy()
#         return {'image': image, 'label': label}


# class RandomNoise(object):
#     def __init__(self, mu=0, sigma=0.1):
#         self.mu = mu
#         self.sigma = sigma

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         noise = numpy.clip(self.sigma * numpy.random.randn(image.shape[0], image.shape[1], image.shape[2]), -2*self.sigma, 2*self.sigma)
#         noise = noise + self.mu
#         image = image + noise
#         return image, label


# class CreateOnehotLabel(object):
#     def __init__(self, num_classes):
#         self.num_classes = num_classes

#     def __call__(self, sample):
#         image, label = sample['image'], sample['label']
#         onehot_label = numpy.zeros((self.num_classes, label.shape[0], label.shape[1], label.shape[2]), dtype=numpy.float32)
#         for i in range(self.num_classes):
#             onehot_label[i, :, :, :] = (label == i).astype(numpy.float32)
#         return {'image': image, 'label': label, 'onehot_label': onehot_label}


# class ToTensor_acdc(object):
#     """Convert ndarrays in sample to Tensors."""
#     def __call__(self, sample):
#         image = sample['image']
#         cons_image = sample['cons_image']
#         return {'image': torch.from_numpy(image).unsqueeze(0),
#                 'label': torch.from_numpy(sample['label']).long(),
#                 'x_range': sample['normal_range_x'], 'y_range': sample['normal_range_y']}, \
#                {'image': torch.from_numpy(cons_image).unsqueeze(0), 'label': torch.from_numpy(sample['cons_label']).long(),
#                 'x_range': sample['cons_range_x'], 'y_range': sample['cons_range_y']}
