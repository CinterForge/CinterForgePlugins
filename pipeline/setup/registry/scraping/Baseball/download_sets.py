import urllib.request 
import time

startSet = 10
endSet = 20 #416205
for i in range(startSet,endSet+1):
    url = "https://www.tcdb.com/PrintChecklist.cfm/sid/" + str(i)
    file = "Sets/" + str(i) + ".html"
    urllib.request.urlretrieve(url, file)
    print(file + "," + url)
    time.sleep(0.5)
