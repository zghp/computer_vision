**results\_run1.txt is the output of the first run**



!pip install -q kagglehub

!python dog\_emotions.py --download



* The commands used are as above ^
* The gogle colab tab got disconnected so i just managed to copy the output before refreshing the tab.





**results\_run2.txt is the output of the 2nd run**



!pip install -q kagglehub

!python dog\_emotions.py --download 2>\&1 | tee results.txt

from google.colab import files

for f in \["results.txt", "training\_curves.png", "confusion\_matrix.png",

&#x20;         "wrong\_predictions.png", "best\_dog\_emotion\_model.keras"]:

&#x20;   files.download("/content/" + f)



* The commands used are as above ^
* The files got downloaded automatically once the training ended

