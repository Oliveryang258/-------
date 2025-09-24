import numpy as np
import argparse
import cv2
import myutils
#设置参数
ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="path to input image")
ap.add_argument("-t", "--template", required=True, help="path to template OCR-A image")
args = vars(ap.parse_args())

#指定信用卡类型(类似状态机)
FIRST_NUMBER = {
    "3": "American Express",
    "4": "Visa",
    "5": "MasterCard",
    "6": "Discover Card"
}

#封装显示图像的函数
#para: name 以什么名字显示图片
def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

#对模板进行处理
#1,读取一个模板图像
img = cv2.imread(args["template"])
#cv_show('img',img)
#2，转为灰度图
ref = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
#cv_show('ref',ref)
#3,二值图像
#使用cv2.THRESH_BINARY_INV是因为希望二值化后图像里面背景是黑的，数字是白的，[1]是因为这里只接收图像信息，而函数正常来说会返回阈值和图像信息这两个值
ref = cv2.threshold(ref,10,255,cv2.THRESH_BINARY_INV)[1]
#cv_show('ref',ref)
#4,计算轮廓
#cv2.RETR_EXTERNAL只检测外形轮廓，cv2.CHAIN_APPROX_SIMPLE只保留终点坐标
refCnts,hierarchy = cv2.findContours(ref.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
#5，绘制轮廓
cv2.drawContours(img,refCnts,-1,(0,0,255),3)
#cv_show('img',img)
#6,对获得的模板轮廓按数字大小来排序
refCnts = myutils.sort_contours(refCnts,method="left-to-right")[0]
#7,将轮廓与数字进行一一匹配来制成字典
digits = {}

#遍历每一个轮廓
for(i,c) in enumerate(refCnts):
    #计算外接矩形并且框为合适大小
    (x,y,w,h) = cv2.boundingRect(c)
    #将图像切割为最小外接矩形的大小，即刚好就是数字的轮廓
    roi = ref[y:y+h,x:x+w]
    roi = cv2.resize(roi,(60,100))
    #将数字和模板进行匹配
    digits[i] = roi

#cv_show('img',digits[0])

#对输入数据进行处理
rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT,(9,3))
sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
#1,读取输入图像并做预处理
image = cv2.imread(args["image"])
#cv_show("image",image)
image = myutils.resize(image,width=300)
gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
#cv_show('gray',gray)

#2,礼帽操作，突出更明亮的区域或者可以选择别的预处理结果
tophat = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,rectKernel)
#cv_show('tophat',tophat)
gradX = cv2.Sobel(tophat,ddepth=cv2.CV_32F,dx=1,dy=0,ksize=-1)
#下面的方法是手动进行归一化
gradX = np.absolute(gradX)
(minVal,maxVal) = (np.min(gradX),np.max(gradX))
gradX = (255 * ((gradX - minVal)/(maxVal - minVal)))
#cv2.imshow需要格式为uint8才能显示图片
gradX = gradX.astype("uint8")
#cv_show('gradX',gradX)

#3,进行闭操作（先膨胀再腐蚀），将一组四个数字连在一起
gradX = cv2.morphologyEx(gradX,cv2.MORPH_CLOSE,rectKernel)
#cv_show('gradX',gradX)

#4,进行二值化，THRESH OTSU会自动寻找合适的阈值,适合双峰（即只有两类要区分的），需要把阈值设为0
thresh = cv2.threshold(gradX,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
#cv_show('thresh',thresh)

#5,再次闭操作，使分块效果更明显
thresh = cv2.morphologyEx(thresh,cv2.MORPH_CLOSE,sqKernel)
#cv_show('thresh',thresh)

#6,计算轮廓
threshCnts,hierarchy = cv2.findContours(thresh.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
cnts = threshCnts
cur_img = image.copy()
#在原始图像中画出前面计算出来的轮廓
cv2.drawContours(cur_img,cnts,-1,(0,0,255),3)
#cv_show('img',cur_img)
#用来存放有价值的区域
locs = []

#遍历轮廓
for (i,c) in enumerate(cnts):
    (x,y,w,h) = cv2.boundingRect(c)
    #计算长宽比，根据长宽比来过滤掉不用的矩形，筛选出数字所在的矩形
    ar = w/float(h)

    if ar > 2.5 and ar < 4.0:

        if (w > 40 and w < 55) and (h > 10 and h < 20):

            locs.append((x,y,w,h))

#将合适的轮廓从左到右对齐
locs = sorted(locs,key=lambda x:x[0])
output = []

#遍历每一个轮廓中的数字
for (i,(gx,gy,gw,gh)) in  enumerate(locs):
    groupoutput = []

    #根据坐标提取每一个组
    group = gray[gy - 5:gy + gh + 5, gx - 5: gx + gw +5]
    #cv_show('group',group)
    #预处理,轮廓检测
    group = cv2.threshold(group,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    #cv_show('group',group)
    digitCnts,hierarchy = cv2.findContours(group.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    digitCnts = myutils.sort_contours(digitCnts,method="left-to-right")[0]

    #计算每一组中的每一个数值
    for c in digitCnts:
        (x,y,w,h) = cv2.boundingRect(c)
        roi = group[y:y+h,x:x+w]
        roi = cv2.resize(roi,(60,100))
        #cv_show('roi',roi)

        #计算匹配得分
        scores = []

        #在模板中计算每一个得分
        for(digit,digitROI) in digits.items():
            #使用模板匹配函数
            result = cv2.matchTemplate(roi,digitROI,cv2.TM_CCOEFF)
            #只需要提取里面的得分即可
            (_, score, _, _) = cv2.minMaxLoc(result)
            scores.append(score)

        #得到最合适的数字
        groupoutput.append(str(np.argmax(scores)))  
    #画出来
    cv2.rectangle(image,(gx - 5,gy - 5),(gx + gw + 5,gy + gh + 5),(0,0,255),1)
    cv2.putText(image,"".join(groupoutput),(gx,gy-15),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,255),2)
    #得到结果
    output.extend(groupoutput)

# 打印结果
print("Credit Card Type: {}".format(FIRST_NUMBER[output[0]]))
print("Credit Card #: {}".format("".join(output)))
cv2.imshow("Image", image)
cv2.waitKey(0)
