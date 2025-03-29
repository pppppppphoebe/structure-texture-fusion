
import pyiqa
import torch
 
niqe_metric = pyiqa.create_metric('niqe').cuda('cuda:1')

def niqe(filepath):
    niqe_score = niqe_metric(filepath)
    return niqe_score.item()
 

## testing ##
#img3_path = "./workdir/exp/Sample_241/target.jpg" #target img
#print(niqe(img3_path))






