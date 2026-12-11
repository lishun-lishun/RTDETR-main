"""Fixed experimental identities; receiver/source indices 0,1,2 = P3,P4,P5."""
MAIN={
 'NR1':('R0','Independent projection'), 'NR2':('R0','Semantic delta broadcast'),
 'NR3':('R0','Complementary residual prediction'),
 'NL1':('L2','Frozen route-aware compensation'), 'NL2':('L2','Joint global budget routing'),
 'NL3':('L2','Long-range P5-to-P3 bridge'),
 'ND1':('D3','Demand continuity'), 'ND2':('D3','Local discriminative query'),
 'ND3':('D3','Detail/semantic dual stream'),
 'NC1':('C3','Freshness calibration'), 'NC2':('C3','Memory reuse'),
 'NC3':('C3','Boundary incremental update'),
}
CROSS={f'{b}_{n}':(b,MAIN[n][1]) for b in ('L2','D3','C3') for n in ('NR1','NR2')}
EXPS={**MAIN,**CROSS,'LF0':('L2','Frozen L2 + native slim CCFM'),
      'NR3_noaux':('R0','Complementary residual without prediction loss'),
      'ND1_noprior':('D3','Current query only'),
      'NC1_noaux':('C3','Freshness without calibration loss')}
PLAN_REQUIRED={'NL1','LF0'}
CH=(36,72,144); STRIDES=(8,16,32); NECK_CH=(36,72,256)
SLIM='RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml'
NATIVE_RECIPE=dict(epochs=150,patience=0,batch=8,imgsz=640,optimizer='AdamW',lr0=.0001,lrf=.1,momentum=.9,weight_decay=.0001,warmup_epochs=5.,cos_lr=True,amp=True,mosaic=0.,close_mosaic=0,mixup=0.,copy_paste=0.,deterministic=False,workers=8,pretrained=False,plots=True)

def kind(exp):
    return exp.split('_')[1] if exp in CROSS else exp.split('_')[0]
