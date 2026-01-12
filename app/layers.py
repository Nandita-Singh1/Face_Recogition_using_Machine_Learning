# Custom L1 Distance layer module
#


#import tensorflow as tf
#from tensorflow.keras.layers import Layer

#class L1Dist(Layer):
    #Init method overloading
    #def __init__(self,**kwargs):
        #super().__init__()

    #def call(self,input_embedding,validation_embedding):
        #return tf.math.abs(input_embedding-validation_embedding)

import tensorflow as tf
from tensorflow.keras.layers import Layer

class L1Dist(Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, input_embedding, validation_embedding):
        return tf.math.abs(input_embedding - validation_embedding)

    