## Download Tensorflow Model

 - Clone the TensorflowModel by running    
    `git clone https://github.com/tensorflow/models.git` 
 - Download the pre-trained ssd mobilenet model [here](http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v1_coco_11_06_2017.tar.gz). We will train our model on the pre-trained model which helps to save a lot of time
 
 ## Set up environment
 - Enter the Tensorflow directory    
    `cd models/research`
 - Activate the tensorflow1.6 environment built in this [tutorial](https://github.com/ichbinblau/tfrecord_generator/wiki/Install-tensorflow-gpu-1.6-for-Ubuntu-16.04#install-tensorflow)    
	 `source activate tensorflow1.6`
 - Add TF-slim to PythonPath    
    `protoc object_detection/protos/*.proto --python+out=.`   
    `export PYTHONPATH=$PYTHONPATH:$(pwd):$(pwd)/slim`
    
## Configurations
 - Create a folder for training    
    `mkdir -p object_detection/ssd_model`
 - Create a folder for the pre-trained model    
	 `mkdir -p object_detection/ssd_model/ssd_mobilenet`    
	 `tar xzvf ssd_mobilenet_v1_coco_11_06_2017.tar.gz -c object_detection/ssd_model/ssd_mobilenet`
 -  Copy the training dataset to the folder. We suppose the record files are located in the `models/research` directory    
	 `cp test_train.record test_val.record object_detection/ssd_model`
- Copy the sample configuration files to `ssd_model`    
	`cp object_detection/data/pascal_label_map.pbtxt object_detection/ssd_model/`      
	`cp object_detection/samples/configs/ssd_mobilenet_v1_pets.config object_detection/ssd_model/`
- Update the configuration files    
	The `pascal_label_map.pbtxt` file registers all the object classes.  Remove the unnecessary classes and add the classes you are going to train. eg.
	
		item {
    	  id: 1
    	  name: 'zombie'
    	}
    
    	item {
    	  id: 2
    	  name: 'person'
    	}
    	
    	item {
    		  id: 3
    		  name: 'bigfoot'
    	}
	After that, open the `ssd_mobilenet_v1_pets.config` file. 
	- Change the `num_classes` to the number of the class you actually have. 
	eg. `num_classes: 3` in our case
	- Configure the actual path to the record files, the pre-trained models and the pbtxt file. Point the `fine_tune_checkpoint` to where the pre-trained is.  Set the `num_steps` smaller if the dataset is not big.  Update the `input_path` and `label_map_path` for both the train and validation dataset. 

            fine_tune_checkpoint: "/home/theresa/project/models/research/object_detection/ssd_model/ssd_mobilenet/model.ckpt"
    		from_detection_checkpoint: true
    		num_steps: 60000
        
        	train_input_reader: {
        	  tf_record_input_reader {
        	    input_path: "/home/theresa/project/models/research/object_detection/ssd_model/test_train.record"
        	  }
        	  label_map_path: "/home/theresa/project/models/research/object_detection/ssd_model/pascal_label_map.pbtxt"
        	}
        
        	eval_input_reader: {
        	  tf_record_input_reader {
        	    input_path: "/home/theresa/project/models/research/object_detection/ssd_model/test_val.record"
        	  }
        	  label_map_path: "/home/theresa/project/models/research/object_detection/ssd_model/pascal_label_map.pbtxt"
        	  shuffle: false
        	  num_readers: 1
        	}

## Train models

 - Create a script in `object_detection/ssd_model` named train.sh
 
        #!/bin/bash
  
    	mkdir -p logs/
    	mkdir -p train_logs
    	now=$(date +"%Y%m%d_%H%M%S")
    	python ../train.py \
    	    --logtostderr \
    	    --pipeline_config_path=ssd_mobilenet_v1_pets.config \
    	    --train_dir=train_logs 2>&1 | tee logs/train_$now.txt &

 - Start the training by running    
    `cd object_detection/VOC2012/ssd_mobilenet/ && ./train.sh`
 - In the meantime, you can start the evaluation process. Create a script in `object_detection/ssd_model` named eval.sh
	
        #!/bin/bash
    
    	mkdir -p eval_logs
    	python ../eval.py \
    	    --logtostderr \
    	    --pipeline_config_path=ssd_mobilenet_v1_pets.config \
    	    --checkpoint_dir=train_logs \
    	    --eval_dir=eval_logs &
- Run the eval process while doing the training
	If there are more than one GPU in your machine, specify the GPU to use like this `CUDA_VISIBLE_DEVICES=1 ./eval.sh`
	Otherwise, change the code to share the GPU resource.
	Add the line below to line 340 in file `object_detection/trainer.py`. It means that training takes up 60% percent of the GPU resource.  
	`session_config.gpu_options.per_process_gpu_memory_fraction = 0.6`
	And then start the eval process `./eval.sh`
 - Start the dashboard and visit http://localhost:6006/ to visualize the training result
 	 
         cd object_detection/ssd_model
    	 tensorboard --logdir .

## Test 
- Export the model. When it reaches the training steps, the process exits. Then we could export the model. Create a script called export.sh in `object_detection/ssd_model`. Replace 60000 with the actual step you set in the config file.

        #!/bin/bash
    
    	mkdir -p model
    	python ../export_inference_graph.py \
    	    --input_type image_tensor \
    	    --pipeline_config_path ssd_mobilenet_v1_pets.config \
    	    --trained_checkpoint_prefix train_logs/model.ckpt-60000 \
    	    --output_directory model/ 
- Test the model
	- Run object_detection_tutorial.ipynb in `object_detection/`. 
	- Put some test images in the `object_detection/test_images` directory. Change the number of classes `NUM_CLASSES = 3`.  
	- Update the pbtxt file path `PATH_TO_LABELS = os.path.join('ssd_model', 'pascal_label_map.pbtxt')`. 
	- And update the path to the actual model `MODEL_NAME=ssd_model/model`and comment these lines because we are not going to download model from anywhere. 

		    #opener = urllib.request.URLopener()
		    #opener.retrieve(DOWNLOAD_BASE + MODEL_FILE, MODEL_FILE)
		    #tar_file = tarfile.open(MODEL_FILE)
		    #for file in tar_file.getmembers():
		    #file_name = os.path.basename(file.name)
		    #if 'frozen_inference_graph.pb' in file_name:
		    #tar_file.extract(file, os.getcwd())
- Finally, click Cell->Run All to trigger the test. It takes a few minutes if there are too many test images. The target objects will be circled by a bounding box in the output. 

## Errors
- I got an error `TypeError: __init__() got an unexpected keyword argument 'dct_method'` in file `data_decoders/tf_example_decoder.py` when I was trying to run the training.  I googled a bit and found that it is due to the version mismatch. It is an known [issue](https://github.com/tensorflow/models/issues/3476) in tensorflowModel. One workaround is to comment the dct_method parameter in line 110:

      #dct_method=dct_method),
 - The font size of the bounding box looks extremely small in Ubuntu 16.04 because the windows font `arial.ttf` has not been installed. 	Then we install the font and point the code to the font path. 
 
	    echo ttf-mscorefonts-installer msttcorefonts/accepted-mscorefonts-eula select true | debconf-set-selections
	    apt-get install -y ttf-mscorefonts-installer debconf-utils apt-transport-https
	    fc-cache  # flush the change
	    sed -i "s#'arial.ttf', 24#'/usr/share/fonts/truetype/msttcorefonts/arial.ttf', 24#g" object_detection/utils/visualization_utils.py

## Reference
1. http://wossoneri.github.io/2017/12/12/[Tensorflow]Train-model-with-SSD-MobileNet/
2. https://github.com/datitran/raccoon_dataset
3. https://lijiancheng0614.github.io/2017/08/22/2017_08_22_TensorFlow-Object-Detection-API/#disqus_thread
4. https://github.com/tensorflow/models/tree/3f78f4cfd21c786c62bf321c07830071027ebb5e/research/object_detection
