This code is based on https://github.com/phonism/genrec

**Dataset**

Download the dataset from [here](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) and place it in the `dataset\raw\{dataset_name}` folder.

dataset_name -> ['industrial', 'l_beauty', 'software']

**Environment**
```bash
pip install -r requirements.txt
```

**Run**
```bash
bash industrial.sh
bash l_beauty.sh
bash software.sh
```