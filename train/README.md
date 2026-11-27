# 用自己的数据微调（在 Kaggle 免费 GPU 上）

网页里用的是 Real-ESRGAN 官方预训练权重。想让它更适合你自己的图片（比如老照片、某类截图），可以在 Kaggle Notebook（开启 GPU T4 x2）里微调：

```bash
git clone https://github.com/xinntao/Real-ESRGAN && cd Real-ESRGAN
pip install basicsr facexlib gfpgan && pip install -r requirements.txt && python setup.py develop
# 1) 把你的高清图放到 datasets/mydata/hr（几百张即可）
python scripts/generate_multiscale_DF2K.py --input datasets/mydata/hr --output datasets/mydata/multiscale
python scripts/generate_meta_info.py --input datasets/mydata/multiscale --root datasets/mydata --meta_info datasets/mydata/meta_info.txt
# 2) 下载预训练权重作为起点
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth -P experiments/pretrained_models
# 3) 复制 options/finetune_realesrgan_x4plus.yml，把 network_g 改成 SRVGGNetCompact(num_feat=64,num_conv=32)，
#    pretrain_network_g 指向上面的权重，datasets 指向 datasets/mydata，然后：
python realesrgan/train.py -opt options/my_finetune.yml --auto_resume
```

训练完把 `experiments/<名字>/models/net_g_latest.pth` 用本项目 `train/export.py` 导出成 `models/fast.onnx`，替换后推送，网页就会用你的新模型。
