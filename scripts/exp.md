cd /data1/experiment
conda activate mamba2

## DynamicWHAR

python main.py --model DynamicWHAR  --dataset opp_24_12 --Scheduling_lambda 0.995  --times 3
python main.py --model DynamicWHAR  --dataset opp_60_30 --Scheduling_lambda 0.995  --times 3
python main.py --model DynamicWHAR  --dataset skoda_right_78_39 --Scheduling_lambda 0.995   --times 3


### DeepConvMamba

python main.py --model DeepConvSSM  --dataset opp_24_12 --Scheduling\_lambda 0.995  --times 3
python main.py --model DeepConvSSM  --dataset opp_60_30 --Scheduling\_lambda 0.995  --times 3
python main.py --model DeepConvSSM  --dataset skoda_right_78_39 --Scheduling_lambda 0.995   --times 3


