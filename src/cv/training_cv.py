from model_cv import extract_all, build_vocabulary, bow_histograms, make_classifier

# 1. load CIFAR-10 + make the same 40k/10k split as the CNN
# 2. for each setting in your grid:
#       extract → build vocab (train only) → histograms → fit classifier → val accuracy
# 3. save results.csv
# 4. retrain best setting on 40k → save kmeans + classifier with joblib