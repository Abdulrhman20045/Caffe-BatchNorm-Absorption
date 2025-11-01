# **************************************
# ***** Richard Zhang / 2016.06.04 *****
# **************************************
# BatchNorm absorption into convolution layers
# Supports only conv-batchnorm pairs
# Unsupported: deconv layers, fc layers

import argparse
import numpy as np
import caffe

def parse_args():
    parser = argparse.ArgumentParser(description='BatchNorm absorption')
    parser.add_argument('--gpu', dest='gpu', help='GPU id', type=int, default=0)
    parser.add_argument('--prototxt_in', dest='prototxt_in', help='prototxt with batchnorm', type=str, default='')
    parser.add_argument('--prototxt_out', dest='prototxt_out', help='prototxt without batchnorm', type=str, default='')
    parser.add_argument('--caffemodel_in', dest='caffemodel_in', help='caffemodel with batchnorm', type=str, default='')
    parser.add_argument('--caffemodel_out', dest='caffemodel_out', help='caffemodel without batchnorm', type=str, default='')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

    gpu_id = args.gpu
    PROTOTXT1_PATH = args.prototxt_in
    PROTOTXT2_PATH = args.prototxt_out
    MODEL_PATH = args.caffemodel_in
    MODEL2_PATH = args.caffemodel_out

    caffe.set_mode_gpu()
    caffe.set_device(gpu_id)

    net1 = caffe.Net(PROTOTXT1_PATH, MODEL_PATH, caffe.TEST)
    net2 = caffe.Net(PROTOTXT2_PATH, MODEL_PATH, caffe.TEST)

    net1.forward()
    net2.forward()

    BN_INDS = np.where(np.array([layer.type for layer in net1.layers])=='BatchNorm')[0]
    BN_NAMES = np.zeros(BN_INDS.shape,dtype='S50')
    LIN_NAMES = np.zeros(BN_INDS.shape,dtype='S50')
    PRE_NAMES = np.zeros(BN_INDS.shape,dtype='S50')
    POST_NAMES = np.zeros(BN_INDS.shape,dtype='S50')
    PRE_POST = -1+np.zeros(BN_INDS.shape)
    CONV_DECONV = -1+np.zeros(BN_INDS.shape)

    for (ll,bn_ind) in enumerate(BN_INDS):
        BN_NAMES[ll] = net1._layer_names[bn_ind]
        if(net1.layers[bn_ind-1].type=='Convolution' or net1.layers[bn_ind-1].type=='Deconvolution'):
            PRE_POST[ll] = 0
            LIN_NAMES[ll] = net1._layer_names[bn_ind-1]
            POST_NAMES[ll] = net1._layer_names[bn_ind+1]
            CONV_DECONV[ll] = 0 if net1.layers[bn_ind-1].type=='Convolution' else 1
        elif(net1.layers[bn_ind+1].type=='Convolution' or net1.layers[bn_ind+1].type=='Deconvolution'):
            PRE_POST[ll] = 1
            LIN_NAMES[ll] = net1._layer_names[bn_ind+1]
            POST_NAMES[ll] = net1._layer_names[bn_ind+3]
            CONV_DECONV[ll] = 0 if net1.layers[bn_ind+1].type=='Convolution' else 1
        PRE_NAMES[ll] = net1.bottom_names[BN_NAMES[ll]][0]

    for ll in range(BN_INDS.size):
        bn_ind = BN_INDS[ll]
        BN_NAME = BN_NAMES[ll]
        PRE_NAME = PRE_NAMES[ll]
        LIN_NAME = LIN_NAMES[ll]

        C = net1.blobs[BN_NAME].data.shape[1]
        in_blob = net1.blobs[PRE_NAME].data
        scale_factor = 1./net1.params[BN_NAME][2].data[...]
        mean = scale_factor * net1.params[BN_NAME][0].data[...]
        scale = scale_factor * net1.params[BN_NAME][1].data[...]

        slopes = np.sqrt(1./scale)
        offs = -mean*slopes

        if(PRE_POST[ll]==0): # linear layer is before
            if(CONV_DECONV[ll]==0: # convolution
                net2.params[LIN_NAME][0].data[...] = net1.params[LIN_NAME][0].data[...]*slopes[:,np.newaxis,np.newaxis,np.newaxis]
                net2.params[LIN_NAME][1].data[...] = offs + (slopes*net1.params[LIN_NAME][1].data)
            else:
                print('*** Deconvolution not implemented ***')
        else:
            print('*** Not implemented ***')

    net2.save(MODEL2_PATH)

    for arg in vars(args):
        print('[%s] =' % arg, getattr(args, arg))
    print('Saved model into:', MODEL2_PATH)
