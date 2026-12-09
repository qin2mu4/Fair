### SID

Code of SID construction is based on https://github.com/phonism/genrec

**Dataset**

Download the dataset from [here](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) and place it in the `dataset\raw\{dataset_name}` folder.

dataset_name -> ['industrial', 'l_beauty', 'software']

**Environment**

```bash
pip install -r ./SID/requirements.txt
```

**Run**

```bash
bash ./SID/industrial.sh
bash ./SID/l_beauty.sh
bash ./SID/software.sh
```

### LLM

Code of LLM finetuning is based on https://github.com/RUCAIBox/LC-Rec/

**Environment**

```bash
pip install -r ./LLM/requirements.txt
```

**Run**

```bash
bash ./LLM/Train_LLM/run/train_industrial.sh
bash ./LLM/Train_LLM/run/train_l_beauty.sh
bash ./LLM/Train_LLM/run/train_software.sh
```
