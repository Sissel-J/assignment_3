#from jetson_inference import detectNet
#from jetson_utils import videoSource, videoOutput
import jetson.inference
import jetson.utils

net = jetson.inference.detectNet("ssd-mobilenet-v2", threshold=0.5)
#camera = jetson.utils.videoSource("/dev/video0") # '/dev/video0' for V4L2
#camera = jetson.utils.videoSource("~/jetson-inference/examples/my-recognition/polar_bear.jpg") 
camera = jetson.utils.videoSource("~/jetson-inference/python/training/classification/data/pig_monkey_snake_elephant/train/elephant/00001.jpg") 
display = jetson.utils.videoOutput("display://0") # 'my_video.mp4' for file

while display.IsStreaming(): # main loop will go here
	img = camera.Capture()

	if img is None: # capture timeout
		continue
	
	detections = net.Detect(img)
	print(detections)
	display.Render(img)
	display.SetStatus("Object Detection | Network {:.0f} FPS".format(net.GetNetworkFPS()))
