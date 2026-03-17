All of the necesarry resources should be found in the included .zip file with everything needed to run the program. 
pip install datasets needs to be ran in the termninal before the program can be executed. 
converter.py is used to convert the GloVe embedding into a vectorzied format, this has been done so it 
does not need to be ran again.
wordEmbeddings.py is used to train the CBOW and Skip-gram methods. This has also been ran and the 
trained embeddings are included. This does not have to ran to save time
runQueries combines all of the results and compares the wordEmbeddings of all of the results, this can be run
directly, but will take a long time due to the size of the pre-trained embeddings that have been imported. 
biasEmbeddings- NOT WORKING
classification.py trains two different classifiers on a dataset of hockey vs medicine and compare TF-IDF BOW 
vs average word vectors 