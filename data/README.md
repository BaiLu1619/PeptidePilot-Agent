# 数据说明

- `amp_generate.fa`：用于训练本地 AMP-Diffusion 生成模型的抗菌肽序列
- `amp_cls_train.fa` / `amp_cls_test.fa`：抗菌肽倾向分类数据，标签为 `0` 或 `1`
- `hemolysis_train.fa` / `hemolysis_test.fa`：溶血风险分类数据
- `toxicity_train.fa` / `toxicity_test.fa`：毒性风险分类数据

FASTA 标题最后一个 `|` 之后是类别标签。生成序列文件不带标签。
