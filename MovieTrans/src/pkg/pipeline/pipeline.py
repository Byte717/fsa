from pkg.stt import loadTranscriberModel, predictSTT
from pkg.audioGeneration import VoiceReplicator
from pkg.segmentation import NemoApi

import pydub
# putting it all together

class Pipeline(object):
    def __init__(self) -> None:
        
        pass

    def TranslateVideo(self, filePath:str):
        if filePath[-3:] == 'mp3':
            file = open(filePath, "rb")
            
        elif filePath[-3:] == 'mp4':
            pass
        else: 
            raise Exception("un supported file type, try using an mp3 or mp4 file instead")
        pass