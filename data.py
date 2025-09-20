import numpy as np

def _shuffle_pair(x, y):
    idx = np.random.permutation(len(x))
    return x[idx], y[idx]

class Opportunity( object ):

    def __init__( self, name = 'opp_24_12'):
        # 兼容别名：如 opp_24_12_s25、opp_24_12_s50_fps20 等
        if name.startswith('opp_24_12'):
            self._length = 24
        elif name.startswith('opp_60_30'):
            self._length = 60             
            
        self.name               = name
        self._path              = 'Dataset/opp/'
        self._channel_num       = 113
        self._user_num          = 4
        self._act_num           = 17

    def load_data( self, test_user=0 ):

        # 延迟初始化，避免窗口长度在读取首个文件后变更导致拼接失败
        train_x = None
        train_y = np.empty( [0], dtype=int )

        test_x  = None
        test_y  = np.empty( [0], dtype=int )
        print(f'++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        print(f'==> Test User is {test_user}')
        for user_idx in range( self._user_num ):
            features_file = self._path + self.name + '/sub{}_features.npy'.format(user_idx)
            labels_file = self._path + self.name + '/sub{}_labels.npy'.format(user_idx)

            try:
                user_features = np.load(features_file)
                user_labels = np.load(labels_file)

                # 兼容两种存储：
                # 1) 已切窗 [N, W, C]
                # 2) 扁平特征 [N*W*C] 需按 length 重构
                if user_features.ndim == 3:
                    N, W, C = user_features.shape
                    if C != self._channel_num:
                        print(f'⚠️  警告: sub{user_idx} 通道数不匹配 (got {C}), 跳过此用户')
                        continue
                    # 若当前 length 与数据不一致，以数据为准（用于 fps 改变后 W 变化的情况）
                    if W != self._length:
                        self._length = W
                else:
                    expected_size = self._length * self._channel_num
                    if user_features.size % expected_size != 0:
                        print(f'⚠️  警告: sub{user_idx}_features.npy 尺寸异常 ({user_features.size}), 跳过此用户')
                        continue
                    num_samples = user_features.size // expected_size
                    user_features = user_features.reshape(num_samples, self._length, self._channel_num)

                # 若首次确定了长度，初始化容器
                if test_x is None:
                    test_x = np.empty([0, self._length, self._channel_num], dtype=float)
                if train_x is None:
                    train_x = np.empty([0, self._length, self._channel_num], dtype=float)

                if user_idx == test_user: # test user
                    test_x  = np.concatenate( (test_x, user_features), axis=0 )
                    test_y  = np.concatenate( (test_y, user_labels), axis=0 )
                else:
                    train_x  = np.concatenate( (train_x, user_features), axis=0 )
                    train_y  = np.concatenate( (train_y, user_labels), axis=0 )

                print(f'✅ sub{user_idx}: {user_features.shape[0]} 样本加载成功')

            except Exception as e:
                print(f'❌ 错误: 无法加载 sub{user_idx} 的数据: {str(e)}')
                print(f'   跳过此用户的数据')
                continue

        # 若某侧无数据，构造空数组
        if train_x is None:
            train_x = np.empty([0, self._length, self._channel_num], dtype=float)
        if test_x is None:
            test_x = np.empty([0, self._length, self._channel_num], dtype=float)

        train_x, train_y    = _shuffle_pair( train_x, train_y )
        test_x, test_y      = _shuffle_pair( test_x, test_y )

        return train_x, train_y, test_x, test_y 
    
class Realworld( object ):

    def __init__( self, name = 'realworld_40_20'):
        if name.startswith('realworld_40_20'):
            self._length = 40   
        elif name.startswith('realworld_100_50'):
            self._length = 100  
            
        self.name               = name
        self._path              = 'Dataset/realworld/'
        self._channel_num       = 63
        self._user_num          = 13
        self._act_num           = 8    

    def load_data( self, test_user=0 ):
        print(f'++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        print(f'==> Test User is {test_user}')
        train_x = np.empty( [0, self._length, self._channel_num], dtype=float )
        train_y = np.empty( [0], dtype=int )

        test_x  = np.empty( [0, self._length, self._channel_num], dtype=float )
        test_y  = np.empty( [0], dtype=int )

        for user_idx in range( self._user_num ):
            if user_idx == test_user: # training user
                test_x  = np.concatenate( (test_x, np.load(self._path+ self.name + '/sub{}_features.npy'.format(user_idx)) ), axis=0 )
                test_y  = np.concatenate( (test_y, np.load(self._path+ self.name + '/sub{}_labels.npy'.format(user_idx)) ), axis=0 )

            else:
                train_x  = np.concatenate( (train_x, np.load(self._path+ self.name + '/sub{}_features.npy'.format(user_idx)) ), axis=0 )
                train_y  = np.concatenate( (train_y, np.load(self._path+ self.name + '/sub{}_labels.npy'.format(user_idx)) ), axis=0 )

        train_x, train_y    = _shuffle_pair( train_x, train_y )
        test_x, test_y      = _shuffle_pair( test_x, test_y )

        return train_x, train_y, test_x, test_y

class Realdisp( object ):

    def __init__( self, name = 'realdisp_24_12'):
        if name.startswith('realdisp_40_20'):
            self._length = 40
        elif name.startswith('realdisp_100_50'):
            self._length = 100        
            
        self.name               = name
        self._path              = 'Dataset/realdisp/'
        self._channel_num       = 117
        self._user_num          = 10
        self._act_num           = 33        

    def load_data( self, test_user=0 ):
        print(f'++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        print(f'==> Test User is {test_user}')
        # 延迟初始化，避免窗口长度在读取首个文件后变更导致拼接失败
        train_x = None
        train_y = np.empty( [0], dtype=int )

        test_x  = None
        test_y  = np.empty( [0], dtype=int )

        for user_idx in range( self._user_num ):
            features_file = self._path + self.name + '/sub{}_features.npy'.format(user_idx)
            labels_file = self._path + self.name + '/sub{}_labels.npy'.format(user_idx)

            try:
                user_features = np.load(features_file)
                user_labels = np.load(labels_file)

                # 兼容两种存储：
                # 1) 已切窗 [N, W, C]
                # 2) 扁平特征 [N*W*C] 需按 length 重构
                if user_features.ndim == 3:
                    N, W, C = user_features.shape
                    if C != self._channel_num:
                        print(f'⚠️  警告: sub{user_idx} 通道数不匹配 (got {C}), 跳过此用户')
                        continue
                    # 若当前 length 与数据不一致，以数据为准（用于 fps/步长变化后 W 变化的情况）
                    if W != self._length:
                        self._length = W
                else:
                    expected_size = self._length * self._channel_num
                    if user_features.size % expected_size != 0:
                        print(f'⚠️  警告: sub{user_idx}_features.npy 尺寸异常 ({user_features.size}), 跳过此用户')
                        continue
                    num_samples = user_features.size // expected_size
                    user_features = user_features.reshape(num_samples, self._length, self._channel_num)

                # 若首次确定了长度，初始化容器
                if test_x is None:
                    test_x = np.empty([0, self._length, self._channel_num], dtype=float)
                if train_x is None:
                    train_x = np.empty([0, self._length, self._channel_num], dtype=float)

                if user_idx == test_user: # test user
                    test_x  = np.concatenate( (test_x, user_features), axis=0 )
                    test_y  = np.concatenate( (test_y, user_labels), axis=0 )
                else:
                    train_x  = np.concatenate( (train_x, user_features), axis=0 )
                    train_y  = np.concatenate( (train_y, user_labels), axis=0 )

                print(f'✅ sub{user_idx}: {user_features.shape[0]} 样本加载成功')

            except Exception as e:
                print(f'❌ 错误: 无法加载 sub{user_idx} 的数据: {str(e)}')
                print(f'   跳过此用户的数据')
                continue

        # 若某侧无数据，构造空数组
        if train_x is None:
            train_x = np.empty([0, self._length, self._channel_num], dtype=float)
        if test_x is None:
            test_x = np.empty([0, self._length, self._channel_num], dtype=float)

        train_x, train_y    = _shuffle_pair( train_x, train_y )
        test_x, test_y      = _shuffle_pair( test_x, test_y )

        return train_x, train_y, test_x, test_y 

class Skoda( object ):

    def __init__( self, name = 'skoda_24_12'):
        if name.startswith('skoda_right_78_39'):
            self._length = 78    
        elif name.startswith('skoda_right_196_98'):
            self._length = 196
            
        self.name               = name
        self._path              = 'Dataset/skoda/'
        self._channel_num       = 30
        self._user_num          = 1
        self._act_num           = 10

    def load_data( self, test_user=-1 ):
        print(f'++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++')
        print(f'==> Test User is {test_user}')
        train_x = np.load(self._path+ self.name + '/train_data.npy')
        val_x   = np.load(self._path+ self.name + '/val_data.npy')
        test_x  = np.load(self._path+ self.name + '/test_data.npy')

        train_y = np.load(self._path+ self.name + '/train_label.npy')
        val_y   = np.load(self._path+ self.name + '/val_label.npy')
        test_y  = np.load(self._path+ self.name + '/test_label.npy')

        # train_x, train_y    = skutils.shuffle( train_x, train_y )
        # val_x, val_y        = skutils.shuffle( val_x, val_y )
        # test_x, test_y      = skutils.shuffle( test_x, test_y )

        return train_x, train_y, val_x, val_y, test_x, test_y  