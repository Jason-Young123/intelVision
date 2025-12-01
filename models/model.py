# Copyright Â©2022 Sun weiyu and Chen ying. All Rights Reserved.
import torch
from torch import nn


class Conv_real_face_array(nn.Module):
    def __init__(self, length=70):
        super().__init__()
        self.Conv_Layer1 = nn.Conv3d(3, 64, kernel_size=(2, 8, 8), padding=(0, 2, 2))
        self.Conv_Layer2 = nn.Conv3d(64, 32, kernel_size=(1, 5, 5), padding=(0, 2, 2))
        self.BN1 = nn.BatchNorm3d(64)
        self.BN2 = nn.BatchNorm3d(32)
        self.Avgpool1 = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2))
        self.Activation1 = nn.ReLU(inplace=True)

    def forward(self, input):
        output = self.Conv_Layer1(input)
        output = self.BN1(output)
        output = self.Activation1(output)
        output = self.Avgpool1(output)
        output = self.Conv_Layer2(output)
        output = self.BN2(output)
        output = self.Activation1(output)
        return output


class Conv_real_face_array2(nn.Module):
    def __init__(self, length=70):
        super().__init__()
        self.Conv_Layer1 = nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.Conv_Layer2 = nn.Conv3d(64, 8, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.BN1 = nn.BatchNorm3d(64)
        self.BN2 = nn.BatchNorm3d(8)
        self.Avgpool1 = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2))
        self.Activation1 = nn.ReLU(inplace=True)

    def forward(self, input):
        output = self.Conv_Layer1(input)
        output = self.BN1(output)
        output = self.Activation1(output)
        output = self.Avgpool1(output)
        output = self.Conv_Layer2(output)
        output = self.BN2(output)
        output = self.Activation1(output)
        return output







class Conv_residual_array(nn.Module):
    def __init__(self, length=70):
        super().__init__()
        self.Conv_Layer1 = nn.Conv3d(3, 32, kernel_size=(1, 8, 8), padding=(0, 2, 2))
        self.Conv_Layer2 = nn.Conv3d(32, 16, kernel_size=(1, 5, 5), padding=(0, 2, 2))
        self.BN1 = nn.BatchNorm3d(32)
        self.BN2 = nn.BatchNorm3d(16)
        self.Avgpool1 = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2))
        self.Activation1 = nn.Tanh()
        self.Drop = nn.Dropout(0.15)

    def forward(self, input):
        # t0 = time.time()
        output = self.Conv_Layer1(input)
        # t1 = time.time()
        #print('----time check 1: ',t1 - t0, 's')
        
        output = self.BN1(output)
        # t2 = time.time()
        #print('----time check 2: ',t2 - t1, 's')
        
        output = self.Activation1(output)
        # t3 = time.time()
        #print('----time check 3: ',t3 - t2, 's')
        
        output = self.Avgpool1(output)
        # t4 = time.time()
        #print('----time check 4: ',t4 - t3, 's')
        
        output = self.Conv_Layer2(output)
        # t5 = time.time()
        #print('----time check 5: ',t5 - t4, 's')
        
        output = self.Drop(output)
        # t6 = time.time()
        #print('----time check 6: ',t6 - t5, 's')
        
        output = self.BN2(output)
        # t7 = time.time()
        #print('----time check 7: ',t7 - t6, 's')
        
        output = self.Activation1(output)
        # t8 = time.time()
        #print('----time check 8: ',t8 - t7, 's')
        
        return output


class Conv_residual_array2(nn.Module):
    def __init__(self, length=70):
        super().__init__()
        self.Conv_Layer1 = nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.BN1 = nn.BatchNorm3d(32)
        self.Conv_Layer2 = nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(0, 1, 1))
        self.BN2 = nn.BatchNorm3d(64)
        self.Avgpool1 = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2))
        self.Activation1 = nn.Tanh()
        self.Drop = nn.Dropout(0.15)

    def forward(self, input):
        output = self.Conv_Layer1(input)
        output = self.BN1(output)
        output = self.Activation1(output)
        output = self.Avgpool1(output)
        output = self.Conv_Layer2(output)
        output = self.Drop(output)
        output = self.BN2(output)
        output = self.Activation1(output)
        return output


class Conv_residual_array3(nn.Module):
    def __init__(self, length=70):
        super().__init__()
        self.Conv_Layer1 = nn.Conv3d(64, 32, kernel_size=(5, 3, 3), padding=(0, 0, 0))
        self.BN1 = nn.BatchNorm3d(32)
        self.Conv_Layer2 = nn.Conv3d(32, 8, kernel_size=(7, 3, 3), padding=(0, 0, 0))
        self.BN2 = nn.BatchNorm3d(8)
        self.Avgpool1 = nn.AvgPool3d((1, 2, 2), stride=(1, 2, 2))
        self.Activation1 = nn.Tanh()
        self.Drop = nn.Dropout(0.15)

    def forward(self, input):
        output = self.Conv_Layer1(input)
        output = self.BN1(output)
        output = self.Activation1(output)
        output = self.Conv_Layer2(output)
        output = self.Drop(output)
        output = self.BN2(output)
        output = self.Activation1(output)
        output = self.Avgpool1(output)
        return output








class Projection1(nn.Module):
    def __init__(self, num_of_multihead=4):
        super().__init__()
        """win_length默认11，dim默认88"""
        win_length = 11
        dim = 8 * win_length
        self.heads = num_of_multihead
        self.num_of_multihead = self.heads
        self.FCN = nn.Linear(22, 1)
        self.to_q = nn.Linear(dim, dim)
        self.Drop = nn.Dropout(0.1)

    def forward(self, input):
        
        #print('-----------------------in Projection1-----------------------')
        """nn.Linear(88,88)"""
        # print('shape of input: ',input.shape)
        projections = self.to_q(input)
        # print('shape of stage 1: ',projections.shape)
        projections = self.Drop(projections)
        # print('shape of stage 2: ',projections.shape)
        projection_space = projections.unsqueeze(1)
        # print('shape of stage 3: ',projection_space.shape)
        # tt1 = time.time()
        attn_raw_heads = cal_cos_similarity_self(projection_space)
        # print('shape of attn_raw_heads:',attn_raw_heads.shape)
        # tt2 = time.time()
        #print('  --time on cal_cos_similarity: ',tt2 - tt1,'s')
        # attn_raw = attn_raw_heads.squeeze(1)
        # print('shape of attn_raw:',attn_raw.shape)
        
        #print('-------------------------out of Projection1---------------------')
        
        return attn_raw_heads









class Split_Module(nn.Module):
    def __init__(self, slice_lens=11):
        super().__init__()
        self.slice_lens = slice_lens

    def forward(self, input):
        #print('-------------------------in Split-----------------------------------')
        # input = rearrange(input, "b c t -> b t c")
        input = input.permute(0,2,1)
        """从1x8x135变成1x135x8"""
        
        split_slices = []
        """循环125次"""
        for i in range(input.shape[1] + 1 - self.slice_lens):
            split_slices.append(input[:, i:i + self.slice_lens, :].unsqueeze(1))
            """每次将11x8=88个数据展开成一维"""

        # # 假设slice_lens为11
        # slice_lens = 11

        # # 将后两个维度flatten
        # flat_input = input.view(1, -1)

        # # 按照slice_lens进行切片，得到形状为1x96的张量
        # sliced_flat_input = torch.split(flat_input, slice_lens, dim=1)

        # # 将每个切片reshape为1x11x1，然后使用view展开成一维
        # split_slices = [sliced_tensor.view(-1) for sliced_tensor in sliced_flat_input]

        # # 将结果放入一个列表中
        # split_slices = torch.stack(split_slices)  # 将列表中的张量堆叠起来，得到最终结果    
        
        split_result = torch.cat(split_slices, 1)
        b, s, c, t = split_result.shape
        split_result = split_result.view(b, s, c*t)
        # split_result = rearrange(split_result, "b s c t -> b s (c t)")
        """输出尺寸：1x125x88"""
        
        #print('--------------------------out of Split----------------------------------')
        return split_result







def cal_cos_similarity_self1(projection_space):
    print('--------------------------------in cal cos-------------------------------------')
    """125"""
    output_matrix_length = projection_space.shape[2]
    
    """125x125"""
    total_list = [[None for _ in range(output_matrix_length)] for _ in range(output_matrix_length)]
    
    result_list = []
    
    
    """对于125个向量，求||vector||2"""
    mod_list = [  torch.sqrt(torch.matmul(projection_space[:, :, index, :],  
                        #    rearrange(projection_space[:, :, index, :], "b o l -> b l o")  
                             projection_space[:,:,index,:].permute(0,2,1))) 
                            for index in range(output_matrix_length)  ]
    
    
    """对于index从0到124"""
    for index in range(output_matrix_length):
        """对于0到index-1，转置矩阵total_list"""
        for index1 in range(index):
            total_list[index][index1] = total_list[index1][index]
        for index1 in range(index, output_matrix_length):
            total_list[index][index1] = (torch.matmul(projection_space[:, :, index, :],
                                                     projection_space[:, :, index1, :].permute(0,2,1))  
                                                    /(mod_list[index] * mod_list[index1])).squeeze(-1)
        
        local_list_final = torch.cat(total_list[index], dim=-1)
        result_list.append(local_list_final.unsqueeze(dim=-1))
    
    
    total_list_final = torch.cat(result_list, dim=-1)
    print('aa',total_list_final.shape)
    print('-------------------------------out of cal cos-----------------------------------')
    return total_list_final






"""改进后的余弦相似度计算"""
def cal_cos_similarity_self(projection_space):
    output_matrix_length = projection_space.shape[2]
    
    """tmp：125 x 88"""
    tmp = projection_space[0,0,:,:]
    """mat：125 x 125"""
    mat = torch.mm(tmp, torch.transpose(tmp,0,1))
    """vec1：1 x 125； vec2：125 x 1"""
    vec1 = (torch.sqrt(torch.sum(tmp * tmp, 1))).reshape(1,output_matrix_length)
    vec2 = (torch.sqrt(torch.sum(tmp * tmp, 1))).reshape(output_matrix_length,1)
    
    return (mat/vec1/vec2).reshape(1, output_matrix_length, output_matrix_length)
    
    








class super_fusion(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.c = c
        self.Linear_layer = nn.Linear(self.c, 1)
        self.Activation = nn.Sigmoid()

    def forward(self, motion_mask, appearance_mask):
        coefficient = appearance_mask.shape[-1] * appearance_mask.shape[-2]
        appearance_compression = self.Linear_layer(appearance_mask.permute(0,2,3,4,1)).squeeze(-1)
        appearance_compression = self.Activation(appearance_compression)
        b,t,h,w = appearance_compression.shape
        appearance_compression = appearance_compression.view(b*t,h,w)
        # appearance_compression = rearrange(appearance_compression, "b t h w -> (b t) h w")
        appearance_compression_slice = torch.split(appearance_compression, 1, 0)
        appearance_compression_final = []
        for index in range(len(appearance_compression_slice)):
            motion_image_weight = coefficient * appearance_compression_slice[index] / (2 * torch.norm(appearance_compression_slice[index], 1))
            appearance_compression_final.append(motion_image_weight)
        motion_image_weight = torch.cat(appearance_compression_final, 0)
        __,h,w = motion_image_weight.shape
        b = motion_mask.shape[0]

        t = __ // b
        # t = torch.div(__, b, rounding_mode='trunc')
        
        motion_image_weight = motion_image_weight.view(b,t,h,w)
        # motion_image_weight = rearrange(motion_image_weight, "(b t) h w -> b t h w", b=motion_mask.shape[0])
        motion_mask = motion_mask.mul(motion_image_weight.unsqueeze(1))
        return motion_mask, motion_image_weight






"""args.length = 70, args.win_length = 11"""
class Ultimate_model(nn.Module):
    def __init__(self):
        super().__init__()
        length= 70
        win_length = 11
        self.Conv_real_face_array = Conv_real_face_array(length)  # step1
        self.Conv_real_face_array2 = Conv_real_face_array2(length)  # step2
        self.Conv_residual_array = Conv_residual_array(length)
        self.Conv_residual_array2 = Conv_residual_array2(length)
        self.Conv_residual_array3 = Conv_residual_array3(length)
        self.super_fusion = super_fusion()
        self.super_fusion2 = super_fusion(8)
        self.split_module = Split_Module(win_length)
        self.GLOBAL_AVG = nn.AvgPool3d((1, 14, 14))
        self.Projection1 = Projection1()

    def forward(self, input_residual, input_real_face_array):
        # t1 = time.time()
        #print('shape of input_residual: ',input_residual.shape)
        #print('shape of input_real_face: ',input_real_face_array.shape)
        output = self.Conv_real_face_array(input_real_face_array)
        
        # t11 = time.time()
        #print(' --time on stage 1-1 of model: ',t11 - t1,'s')
        
        output_R = self.Conv_residual_array(input_residual)
        #print('shape of input_real_face at fusion 1: ',output.shape)
        #print('shape of input_residual at fusion 1: ',output_R.shape)
        
        # t111 = time.time()
        #print(' --time on stage 1-2 of model: ',t111 - t11,'s')
        
        output_R, face_mask = self.super_fusion(output_R, output)
        # t2 = time.time()
        
        
        #print(' --time on stage 1-3 of model: ',t2 - t111,'s')
        
        
        
        
        
        output = self.Conv_real_face_array2(output)
        # t22 = time.time()
        #print(' --time on stage 2-1 of model: ',t22 - t2,'s')
        
        output_R = self.Conv_residual_array2(output_R)
        
        # t222 = time.time()
        #print(' --time on stage 2-2 of model: ',t222 - t22,'s')
        
        #print('shape of input_residual at fusion 2: ',output_R.shape)
        output_R1, face_mask2 = self.super_fusion2(output_R, output)
        # t3 = time.time()
        
        
        #print(' --time on stage 2-3 of model: ',t3 - t222,'s')

        



        output_R1 = self.Conv_residual_array3(output_R1)
        #print('shape of input_residual after 3 conv: ',output_R1.shape)
        output_R = self.GLOBAL_AVG(output_R1).squeeze(-1).squeeze(-1)
        #print('shape of final output: ',output_R.shape)
        # t4 = time.time()
        #print(' --time on stage 3 of model: ',t4 - t3,'s')
        
        output_R = self.split_module(output_R)
        #print('shape of splitted module: ',output_R.shape)
        attn = self.Projection1(output_R)
        #print('shape of projection: ',attn.shape)
        # t5 = time.time()
        #print(' --time on stage 4 of model: ',t5 - t4,'s')
        #print(attn.shape,face_mask.shape,face_mask2.shape)
        
        return attn, face_mask, face_mask2







def up_down(tensors):
    tensor_result = torch.zeros(tensors.shape)
    for i in range(tensors.shape[0]):
        tensor_result[i, :] = tensors[tensors.shape[0]-i-1, :]
    return tensor_result


class Transformer1(nn.Module):
    def __init__(self, num_of_multihead=4, dim=88, dim_head=22):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.attend2 = nn.Softmax(dim=-2)
        self.heads = num_of_multihead
        inner_dim = dim_head * self.heads
        self.num_of_multihead = self.heads
        self.L1 = nn.Linear(inner_dim, dim, bias=False)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.FCN = nn.Linear(dim_head, 1)
        self.to_out = nn.Sequential(
            self.L1,
            nn.Dropout(0.1),
        )

    def forward(self, input):
        # q = rearrange(self.to_q(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_q(input).shape
        h = self.heads
        d = _ // h
        q = self.to_q(input).view(b, t, h, d).permute(0, 2, 1, 3)

        # k = rearrange(self.to_k(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_k(input).shape
        h = self.heads
        d = _ // h
        k = self.to_k(input).view(b, t, h, d).permute(0, 2, 1, 3)

        # v = rearrange(self.to_v(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_v(input).shape
        h = self.heads
        d = _ // h
        v = self.to_v(input).view(b, t, h, d).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(attn)
        out = torch.matmul(attn, v)
        out = torch.cat(torch.split(out, 1, 1), dim=-1).squeeze(1)
        out = self.to_out(out)
        return out


class Transformer2(nn.Module):
    def __init__(self, num_of_multihead=4, dim=88, dim_head=22):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.attend2 = nn.Softmax(dim=-2)
        self.heads = num_of_multihead
        inner_dim = dim_head * self.heads
        self.num_of_multihead = self.heads
        self.L1 = nn.Linear(inner_dim, dim, bias=False)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.FCN = nn.Linear(dim_head, 1)
        self.to_out = nn.Sequential(
            self.L1,
            nn.Dropout(0.1),
        )

    def forward(self, input):
        # q = rearrange(self.to_q(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_q(input).shape
        h = self.heads
        d = _ // h
        q = self.to_q(input).view(b, t, h, d).permute(0, 2, 1, 3)

        # k = rearrange(self.to_k(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_k(input).shape
        h = self.heads
        d = _ // h
        k = self.to_k(input).view(b, t, h, d).permute(0, 2, 1, 3)

        # v = rearrange(self.to_v(input), 'b t (h d) -> b h t d', h=self.heads)
        b, t, _ = self.to_v(input).shape
        h = self.heads
        d = _ // h
        v = self.to_v(input).view(b, t, h, d).permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(attn)
        out = torch.matmul(attn, v)
        out = torch.cat(torch.split(out, 1, 1), dim=-1).squeeze(1)
        out = self.to_out(out)
        return out


if __name__ == "__main__":
    pass

