"""R0 true original. R1-R6 fixed frequency; D DSFB; L LSR; C CFUR."""
SPECS={
 'R0':('Native Exp32',None,None),
 'R1':('Stage3 late',dict(kind='fixed',schedule=(3,)),None),
 'R2':('Stage3 half',dict(kind='fixed',schedule=(1,3)),None),
 'R3':('Stage4 late',None,dict(kind='fixed',schedule=(1,))),
 'R4':('Minimal fusion',dict(kind='fixed',schedule=(3,)),dict(kind='fixed',schedule=(1,))),
 'R5':('No HR fusion in Stage3/4',dict(kind='fixed',schedule=()),dict(kind='fixed',schedule=())),
 'R6':('Half and late',dict(kind='fixed',schedule=(1,3)),dict(kind='fixed',schedule=(1,))),
 'D1':('Bank static mean',dict(kind='bank',schedule=(3,),mode='mean'),dict(kind='bank',schedule=(1,),mode='mean')),
 'D2':('Bank query',dict(kind='bank',schedule=(3,),mode='query'),dict(kind='bank',schedule=(1,),mode='query')),
 'D3':('Bank query + null',dict(kind='bank',schedule=(3,),mode='null'),dict(kind='bank',schedule=(1,),mode='null')),
 'D4':('Bank two reads + null',dict(kind='bank',schedule=(1,3),mode='null'),dict(kind='bank',schedule=(1,),mode='null')),
 'D5':('Bank Stage3 only',dict(kind='bank',schedule=(3,),mode='null'),None),
 'L1':('Route half budget',dict(kind='route',budget=8),dict(kind='route',budget=4)),
 'L2':('Route half cost-aware',dict(kind='route',budget=8,cost_weight=.02),dict(kind='route',budget=4,cost_weight=.02)),
 'L3':('Route tight cost-aware',dict(kind='route',budget=4,cost_weight=.02),dict(kind='route',budget=2,cost_weight=.02)),
 'C1':('Shared bank full refresh',dict(kind='full'),dict(kind='full')),
 'C2':('Shared bank periodic hold',dict(kind='hold',refresh=(0,2)),dict(kind='hold',refresh=(0,))),
 'C3':('Shared bank low-rank delta',dict(kind='delta',refresh=(0,2)),dict(kind='delta',refresh=(0,))),
 'C4':('Shared bank delta no mid refresh',dict(kind='delta',refresh=(0,)),dict(kind='delta',refresh=(0,))),
}
NECKS={'paper_native':'RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml', 'slim_exp32':'RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml'}
