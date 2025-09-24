import cv2

#para: cnts 一个包含多轮廓的列表，这是从cv2.findContours得到的。
#      method: 一个字符串，用于指定排序方法。默认为"left-to-right"，可选的值还有"right-to-left", "top-to-bottom", "bottom-to-top"。
#results: cnts: 排好序的轮廓列表。
#         boundingBoxes: 与排好序的轮廓一一对应的边界框（bounding boxes）列表。
def sort_contours(cnts, method="left-to-right"):
    reverse = False #用于控制排序是升序还是降序，Flase是升序
    i = 0

    if method == "right-to-left" or method == "bottom-to-top":#如果想从右往左读或者从下往上读就改为降序
        reverse = True

    if method == "top-to-bottom" or method == "bottom-to-top":
        i = 1
    boundingBoxes = [cv2.boundingRect(c) for c in cnts] #用一个最小的矩形，把找到的形状包起来x,y,h,w
    #x: 矩形左上角的x坐标。
    #y: 矩形左上角的y坐标。
    #w: 矩形的宽度。
    #h: 矩形的高度。
    #zip函数的作用：将两个列表的元素一一配对，比如 cnts 是 [c1, c2]，boundingBoxes 是 [b1, b2]，zip之后就变成 [(c1, b1), (c2, b2)]
    #sorted函数作用就是按照前面reverse的标志来进行排序
    #key参数指定了排序的依据。
    #lambda b: 定义了一个匿名函数，参数b代表zip后的一个元素，即 (contour, boundingBox) 这种形式的元组。
    #b[1] 取出这个元组中的第二个元素，也就是 boundingBox，即 (x, y, w, h)。
    #b[1][i] 最终取出 boundingBox 中的第 i 个值。根据我们之前的设置，如果i=0，就取出x坐标；如果i=1，就取出y坐标。
    #最后sorted函数的效果就是如果是左右方向就根据你左上角点横坐标的大小来排序
    #如果是上下方向就根据你左上角点的纵坐标大小进行排序
    #最后这个zip(*)相当于是zip的逆过程，把前面打包的这两个元素再拆分，这样子就得到了按要求排序的轮廓而不受边框干扰
    (cnts, boundingBoxes) = zip(*sorted(zip(cnts, boundingBoxes),
                                        key=lambda b: b[1][i], reverse=reverse))

    return cnts, boundingBoxes
#和原生resize函数的区别，能够自动保持原图像的长宽比，只需要给长度或者宽度即可
def resize(image, width=None, height=None, inter=cv2.INTER_AREA):
    dim = None
    (h, w) = image.shape[:2]
    if width is None and height is None:
        return image
    if width is None:
        r = height / float(h)
        dim = (int(w * r), height)
    else:
        r = width / float(w)
        dim = (width, int(h * r))
    resized = cv2.resize(image, dim, interpolation=inter)
    return resized