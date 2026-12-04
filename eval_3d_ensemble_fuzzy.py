from utils.paths import data_path
import os
import argparse
import torch

from networks.net_factory import net_factory
from utils.test_patch_ensemble import test_all_case

parser = argparse.ArgumentParser()
parser.add_argument('--dataset_name', type=str, default='Hippocampus', help='dataset_name')
parser.add_argument('--root_path', type=str, default='./', help='Name of Experiment')
parser.add_argument('--exp', type=str, default='Seg-AwMamba', help='exp_name')
parser.add_argument('--model1', type=str, default='vnet', help='model1_name')
parser.add_argument('--model2', type=str, default='MambaSegV2', help='model2_name')
parser.add_argument('--gpu', type=str, default='1', help='GPU to use')
parser.add_argument('--detail', type=int, default=1, help='print metrics for every samples?')
# parser.add_argument('--labelnum', type=int, default=62, help='labeled data')
parser.add_argument('--percent', type=str, default=10, help='trained samples percent')
parser.add_argument('--nms', type=int, default=0, help='apply NMS post-procssing?')
parser.add_argument('--lamda', type=float, default=1.0, help='weight to balance all losses')

FLAGS = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu
snapshot_path = os.path.join(FLAGS.root_path, "seg_awmamba") + "/{}_{}_{}_labelednum_{}percent/".format(FLAGS.dataset_name,FLAGS.model1,FLAGS.model2,FLAGS.percent)

test_save_path =  os.path.join(FLAGS.root_path, "seg_awmamba") + "/{}_{}_{}_labelednum_{}percent/result/".format(FLAGS.dataset_name,FLAGS.model1,FLAGS.model2,FLAGS.percent)


num_classes = 2
if FLAGS.dataset_name == "LA":
    patch_size = (112, 112, 80)
    FLAGS.root_path = data_path('LA')
    with open(FLAGS.root_path + '/test.list', 'r') as f:
        image_list = f.readlines()
    image_list = [FLAGS.root_path + "/2018LA_Seg_Training Set/" + item.replace('\n', '') + "/mri_norm2.h5" for item in image_list]
elif FLAGS.dataset_name == "Pancreas_CT":
    patch_size = (96, 96, 96)
    FLAGS.root_path = data_path('Pancreas')
    with open(FLAGS.root_path + '/test.list', 'r') as f:
        image_list = f.readlines()
    image_list = [FLAGS.root_path + "/Pancreas_h5/" + item.replace('\n', '') + "_norm.h5" for item in image_list]
elif FLAGS.dataset_name == "Knee":
    # patch_size = (112, 112, 80)#原论文
    patch_size = (80, 112, 112)#segmamba
    FLAGS.root_path = data_path('Knee')
    with open(FLAGS.root_path + '/test.txt', 'r') as f:
        image_list = f.readlines()
    image_list = [FLAGS.root_path + "/cropped_h5/" + item.replace('\n', '') + ".h5" for item in image_list]

elif FLAGS.dataset_name == "BraTS2019":
    patch_size = (96, 96, 96)
    FLAGS.root_path = data_path('BraTS2019')
    with open(FLAGS.root_path + '/test.txt', 'r') as f:
        image_list = f.readlines()
    image_list = [FLAGS.root_path + "/BraTS2019_h5/" + item.replace('\n', '') + ".h5" for item in image_list]
elif FLAGS.dataset_name == "Hippocampus":
    patch_size = (64, 64, 64)
    FLAGS.root_path = data_path('Hippocampus/')
    with open(FLAGS.root_path + 'test.txt', 'r') as f:
        image_list = f.readlines()
    image_list = [FLAGS.root_path + "Hippocampus_h5/" + "hippocampus_"+item.replace('\n', '') + ".h5" for item in image_list]

if not os.path.exists(test_save_path):
    os.makedirs(test_save_path)
print(test_save_path)


def calculate_metric():
    net_1 = net_factory(FLAGS.model1, in_chns=1, class_num=num_classes - 1, mode="test")
    save_mode_path_1 = os.path.join(snapshot_path, 'best_model_1_{}.pth'.format(FLAGS.model1))
    net_1.load_state_dict(torch.load(save_mode_path_1, map_location="cpu", weights_only=True), strict=True)
    print("init weight from {}".format(save_mode_path_1))
    net_1.eval()

    net_2 = net_factory(FLAGS.model2, in_chns=1, class_num=num_classes - 1, mode="test")
    save_mode_path_2 = os.path.join(snapshot_path, 'best_model_2_{}.pth'.format(FLAGS.model2))
    net_2.load_state_dict(torch.load(save_mode_path_2, map_location="cpu", weights_only=True), strict=True)
    print("init weight from {}".format(save_mode_path_2))
    net_2.eval()

    if FLAGS.dataset_name == "LA":
        avg_metric = test_all_case(FLAGS.model1,FLAGS.model2, 1, net_1, net_2, image_list, num_classes=num_classes,
                                   patch_size=(112, 112, 80), stride_xy=18, stride_z=4,
                                   save_result=True, test_save_path=test_save_path,
                                   metric_detail=FLAGS.detail, nms=FLAGS.nms)
    elif FLAGS.dataset_name == "Pancreas_CT":
        avg_metric = test_all_case(FLAGS.model1,FLAGS.model2, 1, net_1, net_2, image_list, num_classes=num_classes,
                                   patch_size=(96, 96, 96), stride_xy=16, stride_z=16,
                                   save_result=True, test_save_path=test_save_path,
                                   metric_detail=FLAGS.detail, nms=FLAGS.nms)
    elif FLAGS.dataset_name == "BraTS2019":
        avg_metric = test_all_case(FLAGS.model1,FLAGS.model2, 1, net_1, net_2, image_list, num_classes=num_classes,
                                   patch_size=(96, 96, 96), stride_xy=16, stride_z=16,
                                   save_result=True, test_save_path=test_save_path,
                                   metric_detail=FLAGS.detail, nms=FLAGS.nms)
    elif FLAGS.dataset_name == "Knee":
        avg_metric = test_all_case(FLAGS.model1,FLAGS.model2, 1, net_1, net_2, image_list, num_classes=num_classes,
                                      patch_size=(80, 112, 112), stride_xy=16, stride_z=16,
                                      save_result=True, test_save_path=test_save_path,
                                      metric_detail=FLAGS.detail, nms=FLAGS.nms)
    elif FLAGS.dataset_name == "Hippocampus":
        avg_metric = test_all_case(FLAGS.model1,FLAGS.model2, 1, net_1, net_2, image_list, num_classes=num_classes,
                                   patch_size=(64, 64, 64), stride_xy=16, stride_z=16,
                                   save_result=True, test_save_path=test_save_path,
                                   metric_detail=FLAGS.detail, nms=FLAGS.nms)
    # elif FLAGS.data
    return avg_metric


if __name__ == '__main__':
    metric = calculate_metric()
    print(metric)
